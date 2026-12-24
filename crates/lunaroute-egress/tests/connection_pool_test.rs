//! Integration tests for connection pool behavior
//!
//! These tests verify that the HTTP client correctly handles connection pooling
//! and prevents "stuck request" issues caused by stale connections.

use std::sync::Arc;
use std::time::Duration;
use tokio::time::sleep;

// The server returns the TCP peer address. Consuming the entire body makes
// the connection eligible for reuse before the next request.
async fn peer(client: &reqwest::Client, server: &MockServer) -> String {
    client
        .get(format!("{}/test/1", server.url()))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap()
}

#[tokio::test]
async fn test_connection_pool_reuse() {
    let client = lunaroute_egress::client::create_client(&Default::default()).unwrap();
    let server = start_mock_server().await;
    let first = peer(&client, &server).await;
    for _ in 0..4 {
        assert_eq!(peer(&client, &server).await, first);
    }
    server.shutdown().await;
}

#[tokio::test]
async fn test_connection_pool_idle_timeout() {
    use lunaroute_egress::client::{HttpClientConfig, create_client};
    let config = HttpClientConfig {
        pool_idle_timeout_secs: 1,
        ..Default::default()
    };
    let client = create_client(&config).unwrap();
    let server = start_mock_server().await;
    let first = peer(&client, &server).await;
    assert_eq!(peer(&client, &server).await, first);
    sleep(Duration::from_millis(1100)).await;
    assert_ne!(peer(&client, &server).await, first);
    server.shutdown().await;
}

#[tokio::test]
async fn test_server_closes_idle_connection() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/", listener.local_addr().unwrap());
    let client = lunaroute_egress::client::create_client(&Default::default()).unwrap();
    for _ in 0..2 {
        let server = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut header = Vec::new();
            while !header.ends_with(b"\r\n\r\n") {
                header.push(socket.read_u8().await.unwrap());
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK")
                .await
                .unwrap();
            socket
        };
        let request = async { client.get(&url).send().await.unwrap().text().await.unwrap() };
        let (mut socket, body) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(server, request)
        })
        .await
        .unwrap();
        assert_eq!(body, "OK");
        // Wait for the client to observe the FIN before issuing the next request.
        socket.shutdown().await.unwrap();
        let bytes = tokio::time::timeout(Duration::from_secs(5), socket.read(&mut [0]))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(bytes, 0);
    }
}

struct MockServer {
    url: String,
    shutdown_tx: tokio::sync::oneshot::Sender<()>,
}

impl MockServer {
    fn url(&self) -> &str {
        &self.url
    }
    async fn shutdown(self) {
        let _ = self.shutdown_tx.send(());
    }
}

async fn start_mock_server() -> MockServer {
    use axum::{Router, extract::ConnectInfo, routing::get};
    use std::net::SocketAddr;
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let app = Router::new().route(
        "/test/{id}",
        get(|ConnectInfo(addr): ConnectInfo<SocketAddr>| async move { addr.to_string() }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(async {
            shutdown_rx.await.ok();
        })
        .await
        .unwrap();
    });
    MockServer {
        url: format!("http://{addr}"),
        shutdown_tx,
    }
}

/// Test connection pool behavior under concurrent load
///
/// Verifies that:
/// 1. Multiple concurrent requests work correctly
/// 2. Pool handles concurrent connection reuse
/// 3. No deadlocks or stuck requests under load
#[tokio::test]
async fn test_concurrent_requests() {
    use lunaroute_egress::client::{HttpClientConfig, create_client};

    let config = HttpClientConfig::default();
    let client = Arc::new(create_client(&config).unwrap());

    let server = start_mock_server().await;
    let url = server.url().to_string();

    // Launch 20 concurrent requests
    let mut handles = vec![];
    for i in 0..20 {
        let client = client.clone();
        let url = url.clone();

        let handle = tokio::spawn(async move {
            let response = client.get(format!("{}/test/{}", url, i)).send().await;
            assert!(response.is_ok(), "Concurrent request {} should succeed", i);
        });

        handles.push(handle);
    }

    // Wait for all requests to complete
    for handle in handles {
        handle.await.unwrap();
    }

    server.shutdown().await;
}
