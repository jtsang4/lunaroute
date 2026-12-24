//! Per-request observation shared by native Responses HTTP and WebSocket transports.
//! All parsing and storage runs outside the forwarding task.

use crate::openai::OpenAIPassthroughState;
use crate::types::SessionRequestStats;
use axum::http::HeaderMap;
use chrono::Utc;
use lunaroute_session::{SessionEvent, events::*};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock},
    time::Instant,
};
use uuid::Uuid;

const MAX_TEXT: usize = 1024 * 1024;
const MAX_TOOLS: usize = 512;

// A prompt, tool command or model output can quote an HTTP exchange.
fn safe_text(value: String) -> String {
    static SECRET: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(concat!(
            r#"(?i)\b(?:authorization|(?:set-)?cookie|refresh_token|access_token)["']?\s*[:=]"#,
            r"|\bbearer\s+\S+|\bsk-[a-z0-9_-]{20,}|\beyJ[a-z0-9_-]{10,}\.[a-z0-9_-]+\."
        ))
        .unwrap()
    });
    if SECRET.is_match(&value) {
        "[REDACTED]".to_owned()
    } else {
        value
    }
}

pub(crate) struct Context {
    state: Arc<OpenAIPassthroughState>,
    session_id: Option<String>,
    user_agent: Option<String>,
}

fn session_id(value: &str) -> Option<String> {
    (!value.is_empty()
        && value.len() <= 255
        && value
            .chars()
            .all(|c| c.is_alphanumeric() || c == '-' || c == '_'))
    .then(|| value.to_owned())
}

fn text(value: &Value) -> String {
    if let Some(s) = value.as_str() {
        return s.chars().take(MAX_TEXT).collect();
    }
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|part| part["text"].as_str())
        .flat_map(str::chars)
        .take(MAX_TEXT)
        .collect()
}

fn input_text(input: &Value) -> String {
    if let Some(items) = input.as_array() {
        return items
            .iter()
            .rev()
            .find(|item| item["role"] == "user")
            .map(|item| text(&item["content"]))
            .unwrap_or_default();
    }
    text(input)
}

impl Context {
    pub(crate) fn new(state: Arc<OpenAIPassthroughState>, headers: &HeaderMap) -> Self {
        let header = |key| headers.get(key).and_then(|v| v.to_str().ok());
        Self {
            state,
            session_id: ["session_id", "session-id", "x-session-id"]
                .into_iter()
                .filter_map(header)
                .find_map(session_id),
            user_agent: header("user-agent").map(|s| s.chars().take(255).collect()),
        }
    }

    pub(crate) async fn start(
        &self,
        request: Value,
        streaming: bool,
        start: Instant,
        request_size: usize,
    ) -> Turn {
        let session = self
            .session_id
            .clone()
            .or_else(|| request["session_id"].as_str().and_then(session_id))
            .or_else(|| {
                request["client_metadata"]["session_id"]
                    .as_str()
                    .and_then(session_id)
            })
            .or_else(|| request["prompt_cache_key"].as_str().and_then(session_id))
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let model = request["model"]
            .as_str()
            .unwrap_or("unknown")
            .chars()
            .take(255)
            .collect();
        let turn = Turn {
            state: self.state.clone(),
            session,
            id: Uuid::new_v4().to_string(),
            model: safe_text(model),
            start,
            streaming,
            tokens: TokenTotals::default(),
            tools: HashMap::new(),
            output: String::new(),
            size: 0,
            chunks: 0,
            terminal: None,
        };
        if self.state.session_store.is_some() {
            turn.write(SessionEvent::Started {
                session_id: turn.session.clone(),
                request_id: turn.id.clone(),
                timestamp: Utc::now() - start.elapsed(),
                model_requested: turn.model.clone(),
                provider: "openai".into(),
                listener: "responses".into(),
                is_streaming: streaming,
                metadata: SessionMetadata {
                    user_agent: self.user_agent.clone().map(safe_text),
                    client_ip: None,
                    api_version: None,
                    request_headers: Default::default(),
                    session_tags: vec![],
                },
            })
            .await;
            let input = &request["input"];
            let request_text = safe_text(input_text(input));
            let tool_count = request["tools"].as_array().map_or(0, Vec::len);
            // Persist a projection, so transport metadata and opaque extension fields
            // cannot introduce credentials into stored sessions.
            turn.write(SessionEvent::RequestRecorded {
                session_id: turn.session.clone(),
                request_id: turn.id.clone(),
                timestamp: Utc::now(),
                request_json: json!({"model": turn.model, "input": request_text,
                    "prompt_cache_key": request["prompt_cache_key"].as_str().and_then(session_id)}),
                request_text,
                estimated_tokens: 0,
                stats: RequestStats {
                    pre_processing_ms: 0.0,
                    request_size_bytes: request_size,
                    message_count: input
                        .as_array()
                        .map_or(usize::from(input.is_string()), Vec::len),
                    has_system_prompt: request["instructions"].is_string(),
                    has_tools: tool_count > 0,
                    tool_count,
                },
            })
            .await;
        }
        turn
    }
}

struct Tool {
    name: String,
    id: String,
    arguments: String,
}

pub(crate) struct Turn {
    state: Arc<OpenAIPassthroughState>,
    session: String,
    id: String,
    model: String,
    streaming: bool,
    start: Instant,
    tokens: TokenTotals,
    tools: HashMap<String, Tool>,
    output: String,
    size: usize,
    chunks: u32,
    terminal: Option<&'static str>,
}

impl Turn {
    async fn write(&self, event: SessionEvent) {
        if let Some(store) = &self.state.session_store
            && let Ok(value) = serde_json::to_value(event)
        {
            let _ = store.write_event(None, value).await;
        }
    }

    fn item(&mut self, item: &Value) {
        let Some(kind @ ("function_call" | "custom_tool_call" | "local_shell_call" | "shell_call")) =
            item["type"].as_str()
        else {
            return;
        };
        let Some(id) = item["call_id"].as_str().or_else(|| item["id"].as_str()) else {
            return;
        };
        if id.len() > 255 || (self.tools.len() >= MAX_TOOLS && !self.tools.contains_key(id)) {
            return;
        }
        let tool = self.tools.entry(id.to_owned()).or_insert_with(|| Tool {
            name: safe_text(
                item["name"]
                    .as_str()
                    .unwrap_or(kind)
                    .chars()
                    .take(255)
                    .collect(),
            ),
            id: item["id"]
                .as_str()
                .unwrap_or(id)
                .chars()
                .take(255)
                .collect(),
            arguments: String::new(),
        });
        let args = item["arguments"]
            .as_str()
            .or_else(|| item["input"].as_str());
        if let Some(args) = args.filter(|s| !s.is_empty()) {
            tool.arguments = args.chars().take(8192).collect();
        } else if !item["action"].is_null() {
            tool.arguments = item["action"].to_string().chars().take(8192).collect();
        }
    }

    fn usage(&mut self, response: &Value) {
        if let Some(model) = response["model"].as_str() {
            self.model = safe_text(model.chars().take(255).collect());
        }
        let usage = &response["usage"];
        if !usage.is_object() {
            return;
        }
        let count = |value: &Value| value.as_u64().unwrap_or(0).min(u32::MAX as u64);
        let tokens = &mut self.tokens;
        tokens.total_input = count(&usage["input_tokens"]).max(count(&usage["prompt_tokens"]));
        tokens.total_output =
            count(&usage["output_tokens"]).max(count(&usage["completion_tokens"]));
        tokens.total_cache_read = count(&usage["input_tokens_details"]["cached_tokens"])
            .max(count(&usage["prompt_tokens_details"]["cached_tokens"]));
        tokens.total_cached = tokens.total_cache_read;
        tokens.total_reasoning = count(&usage["output_tokens_details"]["reasoning_tokens"]).max(
            count(&usage["completion_tokens_details"]["reasoning_tokens"]),
        );
        tokens.grand_total = usage["total_tokens"]
            .as_u64()
            .unwrap_or(tokens.total_input + tokens.total_output);
    }

    pub(crate) fn response(&mut self, response: &Value, size: usize) {
        self.size = self.size.saturating_add(size);
        self.usage(response);
        let mut output = String::new();
        for item in response["output"].as_array().into_iter().flatten() {
            self.item(item);
            if item["type"] == "message" && output.len() < MAX_TEXT {
                output.push_str(&text(&item["content"]));
            }
        }
        if !output.is_empty() {
            self.output = output;
        }
        self.terminal = Some(match response["status"].as_str() {
            Some("failed") => "failed",
            Some("cancelled") => "cancelled",
            Some("incomplete") => "incomplete",
            _ if !response["error"].is_null() => "failed",
            _ => "completed",
        });
    }

    /// Returns true for terminal events, including failures without usage.
    pub(crate) fn event(&mut self, event: &Value, fallback: &str, size: usize) -> bool {
        self.size = self.size.saturating_add(size);
        self.chunks = self.chunks.saturating_add(1);
        let kind = event["type"].as_str().unwrap_or(fallback);
        let response = &event["response"];
        self.usage(event);
        match kind {
            "response.created" | "response.in_progress" => self.usage(response),
            "response.output_item.added" | "response.output_item.done" => self.item(&event["item"]),
            "response.function_call_arguments.delta" | "response.custom_tool_call_input.delta" => {
                if let Some(id) = event["item_id"]
                    .as_str()
                    .or_else(|| event["call_id"].as_str())
                    && let Some((_, tool)) = self
                        .tools
                        .iter_mut()
                        .find(|(key, tool)| tool.id == id || *key == id)
                    && let Some(delta) = event["delta"]
                        .as_str()
                        .or_else(|| event["arguments"].as_str())
                    && tool.arguments.len() + delta.len() <= 8192
                {
                    tool.arguments.push_str(delta);
                }
            }
            "response.output_text.delta" => {
                if let Some(delta) = event["delta"].as_str()
                    && self.output.len() + delta.len() <= MAX_TEXT
                {
                    self.output.push_str(delta);
                }
            }
            "response.completed" | "response.done" => self.response(response, 0),
            "response.failed" | "response.cancelled" | "response.incomplete" | "error" => {
                self.usage(response);
                self.terminal = Some(match kind {
                    "response.cancelled" => "cancelled",
                    "response.incomplete" => "incomplete",
                    _ => "failed",
                });
            }
            _ => {}
        }
        self.terminal.is_some()
    }

    pub(crate) async fn finish(mut self, fallback: &str) {
        self.output = safe_text(self.output);
        let elapsed = self.start.elapsed();
        let duration = elapsed.as_millis() as u64;
        let reason = self.terminal.unwrap_or(fallback);
        let success = reason == "completed";
        let t = &self.tokens;
        let mut summary = ToolUsageSummary::default();
        let mut stats = SessionRequestStats {
            input_tokens: t.total_input,
            output_tokens: t.total_output,
            thinking_tokens: t.total_reasoning,
            ..Default::default()
        };
        for (id, tool) in &self.tools {
            *stats.tool_calls.entry(tool.name.clone()).or_default() += 1;
            summary.total_tool_calls += 1;
            summary
                .by_tool
                .entry(tool.name.clone())
                .or_insert(ToolStats {
                    call_count: 0,
                    total_execution_time_ms: 0,
                    avg_execution_time_ms: 0,
                    error_count: 0,
                })
                .call_count += 1;
            if let Some(metrics) = &self.state.metrics {
                metrics.record_tool_call("openai", &self.model, &tool.name);
            }
            self.write(SessionEvent::ToolCallRecorded {
                session_id: self.session.clone(),
                request_id: self.id.clone(),
                timestamp: Utc::now(),
                tool_name: tool.name.clone(),
                tool_call_id: safe_text(id.clone()),
                execution_time_ms: None,
                input_size_bytes: tool.arguments.len(),
                output_size_bytes: None,
                success: None,
                tool_arguments: Some(safe_text(tool.arguments.clone())),
            })
            .await;
        }
        summary.unique_tool_count = summary.by_tool.len() as u32;
        if let Some(tracker) = &self.state.stats_tracker {
            tracker.record_request(self.session.clone(), stats);
        }
        if let Some(metrics) = &self.state.metrics {
            if success {
                metrics.record_request_success(
                    "responses",
                    &self.model,
                    "openai",
                    elapsed.as_secs_f64(),
                );
            } else {
                metrics.record_request_failure(
                    "responses",
                    &self.model,
                    "openai",
                    reason,
                    elapsed.as_secs_f64(),
                );
            }
            metrics.record_tokens(
                "openai",
                &self.model,
                t.total_input as u32,
                t.total_output as u32,
            );
            metrics
                .tokens_cached
                .with_label_values(&["openai", &self.model])
                .inc_by(t.total_cache_read as f64);
            metrics
                .tokens_reasoning
                .with_label_values(&["openai", &self.model])
                .inc_by(t.total_reasoning as f64);
        }
        if self.state.session_store.is_none() {
            return;
        }
        self.write(SessionEvent::ResponseRecorded {
            session_id: self.session.clone(),
            request_id: self.id.clone(),
            timestamp: Utc::now(),
            response_text: self.output.clone(),
            response_json: json!({"output_text": self.output, "status": reason}),
            model_used: self.model.clone(),
            stats: ResponseStats {
                provider_latency_ms: duration,
                post_processing_ms: 0.0,
                total_proxy_overhead_ms: 0.0,
                tokens: TokenStats {
                    input_tokens: t.total_input as u32,
                    output_tokens: t.total_output as u32,
                    total_tokens: t.grand_total.min(u32::MAX as u64) as u32,
                    reasoning_tokens: Some(t.total_reasoning as u32),
                    cache_read_tokens: Some(t.total_cache_read as u32),
                    thinking_tokens: None,
                    cache_creation_tokens: None,
                    audio_input_tokens: None,
                    audio_output_tokens: None,
                    thinking_percentage: None,
                    tokens_per_second: None,
                },
                tool_calls: vec![],
                response_size_bytes: self.size,
                content_blocks: usize::from(!self.output.is_empty()),
                has_refusal: false,
                is_streaming: self.streaming,
                chunk_count: self.streaming.then_some(self.chunks),
                streaming_duration_ms: self.streaming.then_some(duration),
            },
        })
        .await;
        self.write(SessionEvent::Completed {
            session_id: self.session.clone(),
            request_id: self.id.clone(),
            timestamp: Utc::now(),
            success,
            error: (!success).then(|| reason.to_owned()),
            finish_reason: Some(reason.to_owned()),
            final_stats: Box::new(FinalSessionStats {
                total_duration_ms: duration,
                provider_time_ms: duration,
                proxy_overhead_ms: 0.0,
                total_tokens: t.clone(),
                tool_summary: summary,
                performance: Default::default(),
                streaming_stats: None,
                estimated_cost: None,
            }),
        })
        .await;
    }
}
