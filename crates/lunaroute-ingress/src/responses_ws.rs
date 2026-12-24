//! HTTP/1.1 Upgrade tunnel for the Responses API. Forward the original key,
//! negotiated extensions and wire bytes so neither hop synthesizes control frames.

use crate::{
    bypass::{forwardable_headers, openai_target, upstream_request_headers},
    openai::{OpenAIPassthroughState, raw_response},
    responses::{Context, Turn},
};
use axum::{
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
};
use bytes::{Buf, Bytes, BytesMut};
use flate2::{Decompress, FlushDecompress};
use hyper_util::rt::TokioIo;
use std::{io::Cursor, sync::Arc, time::Instant};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    sync::mpsc,
};
use tokio_tungstenite::tungstenite::{
    handshake::derive_accept_key,
    protocol::frame::{
        FrameHeader,
        coding::{Data, OpCode},
    },
};

fn upgrade_headers(mut headers: HeaderMap) -> HeaderMap {
    headers.insert("connection", "Upgrade".parse().unwrap());
    headers.insert("upgrade", "websocket".parse().unwrap());
    headers
}

fn has_token(headers: &HeaderMap, key: &str, token: &str) -> bool {
    headers
        .get_all(key)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .any(|s| s.trim().eq_ignore_ascii_case(token))
}

pub async fn responses_ws_handler(
    State(state): State<Arc<OpenAIPassthroughState>>,
    mut req: Request,
) -> Response {
    let headers = req.headers();
    let Some(key) = headers.get("sec-websocket-key") else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    if req.method() != Method::GET
        || !has_token(headers, "connection", "upgrade")
        || !has_token(headers, "upgrade", "websocket")
        || !has_token(headers, "sec-websocket-version", "13")
    {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let connector = &state.connector;
    let (target, suffix) = match openai_target(req.uri(), headers, connector.codex_auth_enabled()) {
        Ok(route) => route,
        Err(error) => return error.into_response(),
    };
    let responses = suffix.split('?').next() == Some("/responses");
    let expected = derive_accept_key(key.as_bytes());
    let Ok(request) = connector.native_request(
        target,
        Method::GET,
        suffix,
        upgrade_headers(upstream_request_headers(headers)),
        true,
    ) else {
        return StatusCode::BAD_GATEWAY.into_response();
    };
    let Ok(upstream) = request.send().await else {
        return StatusCode::BAD_GATEWAY.into_response();
    };
    if upstream.status() != StatusCode::SWITCHING_PROTOCOLS {
        return raw_response(upstream);
    }
    if !has_token(upstream.headers(), "upgrade", "websocket")
        || !has_token(upstream.headers(), "connection", "upgrade")
        || upstream
            .headers()
            .get("sec-websocket-accept")
            .is_none_or(|v| v != expected.as_str())
    {
        return StatusCode::BAD_GATEWAY.into_response();
    }
    let mut response = StatusCode::SWITCHING_PROTOCOLS.into_response();
    *response.headers_mut() = upgrade_headers(forwardable_headers(upstream.headers()));
    let extensions = upstream
        .headers()
        .get("sec-websocket-extensions")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let Ok(mut server) = upstream.upgrade().await else {
        return StatusCode::BAD_GATEWAY.into_response();
    };
    let context = responses.then(|| Context::new(state.clone(), headers));
    let downstream = hyper::upgrade::on(&mut req);
    tokio::spawn(async move {
        let Ok(client) = downstream.await else { return };
        let mut client = TokioIo::new(client);
        let Some(context) = context else {
            let _ = tokio::io::copy_bidirectional(&mut client, &mut server).await;
            return;
        };
        let start = Instant::now();
        if let Some(metrics) = &state.metrics {
            metrics.record_ws_connection_opened("responses");
        }
        let (tx, rx) = mpsc::channel(256);
        tokio::spawn(observe(rx, state.clone(), context, extensions));
        let (cr, cw) = tokio::io::split(client);
        let (sr, sw) = tokio::io::split(&mut server);
        let _ = tokio::try_join!(relay(cr, sw, tx.clone(), true), relay(sr, cw, tx, false));
        if let Some(metrics) = &state.metrics {
            metrics.record_ws_connection_closed("responses", start.elapsed().as_secs_f64());
        }
    });
    response
}

type Sample = (bool, Bytes, Instant);

async fn relay(
    mut from: impl AsyncRead + Unpin,
    mut to: impl AsyncWrite + Unpin,
    tx: mpsc::Sender<Sample>,
    client: bool,
) -> std::io::Result<()> {
    let mut buf = vec![0; 32 * 1024];
    let mut observer = Some(tx);
    loop {
        let len = from.read(&mut buf).await?;
        if len == 0 {
            return to.shutdown().await;
        }
        // Once a sample is lost the stream is no longer frame-aligned.
        if let Some(tx) = &observer
            && tx
                .try_send((client, Bytes::copy_from_slice(&buf[..len]), Instant::now()))
                .is_err()
        {
            observer = None;
        }
        to.write_all(&buf[..len]).await?;
        to.flush().await?;
    }
}

async fn observe(
    mut rx: mpsc::Receiver<Sample>,
    state: Arc<OpenAIPassthroughState>,
    context: Context,
    extensions: String,
) {
    let mut client = Decoder::new(extensions.contains("client_no_context_takeover"));
    let mut server = Decoder::new(extensions.contains("server_no_context_takeover"));
    let mut current: Option<Turn> = None;
    while let Some((from_client, chunk, at)) = rx.recv().await {
        let (decoder, direction) = if from_client {
            (&mut client, "client")
        } else {
            (&mut server, "server")
        };
        decoder.push(&chunk);
        while let Some((kind, payload)) = decoder.next() {
            if let Some(metrics) = &state.metrics {
                metrics.record_ws_frame("responses", direction, kind);
            }
            let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(&payload) else {
                continue;
            };
            if from_client {
                if value["type"] == "response.create" {
                    if let Some(old) = current.take() {
                        old.finish("interrupted").await;
                    }
                    if value["generate"] != false && value["response"]["generate"] != false {
                        if value["response"].is_object() {
                            value = value["response"].take();
                        }
                        current = Some(context.start(value, true, at, payload.len()).await);
                    }
                }
            } else if let Some(turn) = current.as_mut()
                && turn.event(&value, "", payload.len())
                && let Some(turn) = current.take()
            {
                turn.finish("interrupted").await;
            }
        }
    }
    if let Some(turn) = current {
        turn.finish("interrupted").await;
    }
}

const MAX_MESSAGE: usize = 16 * 1024 * 1024;

/// One decoder per direction. Fragmentation, masking and RFC 7692 context
/// takeover are properties of the wire stream, independent of Responses turns.
struct Decoder {
    wire: BytesMut,
    skip: u64,
    message: Vec<u8>,
    kind: Option<&'static str>,
    compressed: bool,
    reset: bool,
    inflater: Decompress,
}

impl Decoder {
    fn new(reset: bool) -> Self {
        Self {
            wire: BytesMut::new(),
            skip: 0,
            message: Vec::new(),
            kind: None,
            compressed: false,
            reset,
            inflater: Decompress::new(false),
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        let skipped = self.skip.min(chunk.len() as u64);
        self.skip -= skipped;
        self.wire.extend_from_slice(&chunk[skipped as usize..]);
    }

    fn next(&mut self) -> Option<(&'static str, Vec<u8>)> {
        loop {
            let mut cursor = Cursor::new(&self.wire[..]);
            let (header, length) = match FrameHeader::parse(&mut cursor) {
                Ok(Some(frame)) => frame,
                Ok(None) => return None,
                Err(_) => {
                    self.wire.clear();
                    return None;
                }
            };
            let offset = cursor.position() as usize;
            if length > MAX_MESSAGE as u64 {
                self.skip = length.saturating_sub((self.wire.len() - offset) as u64);
                self.wire.clear();
                self.kind = None;
                return None;
            }
            if self.wire.len() < offset + length as usize {
                return None;
            }
            self.wire.advance(offset);
            let mut frame = self.wire.split_to(length as usize);
            match header.opcode {
                OpCode::Data(op @ (Data::Text | Data::Binary)) => {
                    self.kind = Some(if op == Data::Text { "text" } else { "binary" });
                    self.compressed = header.rsv1;
                    self.message.clear();
                }
                OpCode::Data(Data::Continue) if self.kind.is_some() => {}
                _ => continue,
            }
            if self.message.len() + frame.len() > MAX_MESSAGE {
                self.kind = None;
                continue;
            }
            if let Some(mask) = header.mask {
                for (i, byte) in frame.iter_mut().enumerate() {
                    *byte ^= mask[i % 4];
                }
            }
            self.message.extend_from_slice(&frame);
            if !header.is_final {
                continue;
            }
            let kind = self.kind.take()?;
            if !self.compressed {
                return Some((kind, std::mem::take(&mut self.message)));
            }
            if self.reset {
                self.inflater.reset(false);
            }
            self.message.extend_from_slice(&[0, 0, 255, 255]);
            let mut input = self.message.as_slice();
            let mut decoded = Vec::new();
            let mut buffer = [0; 8192];
            loop {
                let (before_in, before_out) = (self.inflater.total_in(), self.inflater.total_out());
                if self
                    .inflater
                    .decompress(input, &mut buffer, FlushDecompress::Sync)
                    .is_err()
                {
                    self.inflater.reset(false);
                    break;
                }
                let read = (self.inflater.total_in() - before_in) as usize;
                let written = (self.inflater.total_out() - before_out) as usize;
                if decoded.len() + written > MAX_MESSAGE {
                    break;
                }
                decoded.extend_from_slice(&buffer[..written]);
                input = &input[read..];
                if input.is_empty() && written < buffer.len() {
                    return Some((kind, decoded));
                }
                if read == 0 && written == 0 {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observes_fragmented_compressed_messages_with_context_takeover() {
        use flate2::{Compress, Compression, FlushCompress};
        let mut encoder = Compress::new(Compression::fast(), false);
        let mut decoder = Decoder::new(false);
        for message in [
            br#"{"type":"response.create","model":"gpt","input":"first"}"#.as_slice(),
            br#"{"type":"response.create","model":"gpt","input":"second"}"#.as_slice(),
        ] {
            let mut encoded = Vec::with_capacity(1024);
            encoder
                .compress_vec(message, &mut encoded, FlushCompress::Sync)
                .unwrap();
            let encoded = encoded.strip_suffix(&[0, 0, 255, 255]).unwrap();
            let mid = encoded.len() / 2;
            let mut frames = vec![0x41, mid as u8];
            frames.extend_from_slice(&encoded[..mid]);
            frames.extend_from_slice(&[0x89, 1, 7, 0x80, (encoded.len() - mid) as u8]);
            frames.extend_from_slice(&encoded[mid..]);
            let mut seen = Vec::new();
            for part in frames.chunks(3) {
                decoder.push(part);
                while let Some((kind, data)) = decoder.next() {
                    assert_eq!(kind, "text");
                    seen.push(data);
                }
            }
            assert_eq!(seen, vec![message.to_vec()]);
        }
    }
}
