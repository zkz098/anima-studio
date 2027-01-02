use super::*;
use std::collections::HashSet;
use std::net::TcpListener;
use std::thread;

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    bytes_to_hex(&h.finalize())
}

fn temp_test_dir(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn spawn_mock_http_server(payload: Vec<u8>, send_chunks: bool) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().expect("mock local addr");
    let url = format!("http://{addr}/model.bin");

    let handle = thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut req_buf = [0u8; 4096];
        let n = stream.read(&mut req_buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&req_buf[..n]);
        let range_start = req.lines().find_map(|line| {
            let lower = line.to_ascii_lowercase();
            let rest = lower.strip_prefix("range: bytes=")?;
            let start = rest.split('-').next()?;
            start.trim().parse::<usize>().ok()
        });

        if let Some(start) = range_start {
            if start >= payload.len() {
                let _ = stream.write_all(
                    format!(
                        "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        payload.len()
                    )
                    .as_bytes(),
                );
                return;
            }
            let slice = &payload[start..];
            let header = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                start,
                payload.len() - 1,
                payload.len(),
                slice.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(slice);
        } else {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(header.as_bytes());
            if send_chunks {
                for chunk in payload.chunks(16) {
                    if stream.write_all(chunk).is_err() {
                        break;
                    }
                    let _ = stream.flush();
                    thread::sleep(Duration::from_millis(5));
                }
            } else {
                let _ = stream.write_all(&payload);
            }
        }
    });

    (url, handle)
}

#[test]
fn catalog_entries_are_valid_and_unique() {
    let mut ids = HashSet::new();
    for entry in CATALOG {
        assert!(ids.insert(entry.id), "duplicate id: {}", entry.id);
        assert!(entry.size_bytes > 0, "zero size: {}", entry.id);
        assert_eq!(entry.sha256.len(), 64, "bad sha256 len: {}", entry.id);
        assert!(
            entry.sha256.chars().all(|c| c.is_ascii_hexdigit()),
            "non-hex sha256: {}",
            entry.id
        );
        assert!(!entry.local_rel_path.starts_with('/'));
        assert!(!entry.local_rel_path.contains(".."));
        assert!(!entry.hf_repo.is_empty() && !entry.hf_path.is_empty());
        assert!(!entry.ms_repo.is_empty() && !entry.ms_path.is_empty());
    }
}

#[test]
fn urls_and_auth_respect_all_three_mirrors() {
    let t5 = find_entry("t5_tokenizer").expect("t5 entry");
    assert_eq!(
        t5.url_for(ModelMirrorSetting::HuggingFace),
        "https://huggingface.co/google-t5/t5-base/resolve/main/tokenizer.json"
    );
    assert_eq!(
        t5.url_for(ModelMirrorSetting::HfMirror),
        "https://hf-mirror.com/google-t5/t5-base/resolve/main/tokenizer.json"
    );
    assert_eq!(
        t5.url_for(ModelMirrorSetting::ModelScope),
        "https://modelscope.cn/models/AI-ModelScope/t5-base/resolve/master/tokenizer.json"
    );

    assert_eq!(
        t5.auth_bearer_for(ModelMirrorSetting::HuggingFace, " hf_123 "),
        Some("hf_123")
    );
    assert_eq!(
        t5.auth_bearer_for(ModelMirrorSetting::HfMirror, "hf_123"),
        Some("hf_123")
    );
    assert_eq!(
        t5.auth_bearer_for(ModelMirrorSetting::ModelScope, "hf_123"),
        None
    );
}

#[test]
fn download_fresh_succeeds_and_verifies_sha256() {
    let dir = temp_test_dir("anima-hub-fresh");
    let dest = dir.join("vae/test.bin");
    let payload = b"hello anima studio download test payload".to_vec();
    let expected_sha = sha256_hex(&payload);
    let (url, server) = spawn_mock_http_server(payload.clone(), false);

    let cancel = CancellationToken::new();
    let mut saw_verifying = false;
    let outcome = download_file_resumable_impl(
        &url,
        &dest,
        payload.len() as u64,
        Some(&expected_sha),
        None,
        false,
        &cancel,
        |p| {
            if p.phase == DownloadPhase::Verifying {
                saw_verifying = true;
            }
        },
    )
    .expect("fresh download should succeed");

    server.join().expect("server thread");
    assert_eq!(outcome, DownloadOutcome::Completed);
    assert!(saw_verifying);
    assert_eq!(fs::read(&dest).expect("read dest"), payload);
    assert!(!part_path_for(&dest).exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn download_resumes_from_partial_file_via_http_range() {
    let dir = temp_test_dir("anima-hub-resume");
    let dest = dir.join("model.bin");
    let payload: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
    let expected_sha = sha256_hex(&payload);

    let part = part_path_for(&dest);
    fs::write(&part, &payload[..400]).expect("seed partial file");
    let (url, server) = spawn_mock_http_server(payload.clone(), false);

    let outcome = download_file_resumable_impl(
        &url,
        &dest,
        payload.len() as u64,
        Some(&expected_sha),
        None,
        false,
        &CancellationToken::new(),
        |_| {},
    )
    .expect("resume download should succeed");

    server.join().expect("server thread");
    assert_eq!(outcome, DownloadOutcome::Completed);
    assert_eq!(fs::read(&dest).expect("read resumed"), payload);
    assert!(!part.exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn download_sha256_mismatch_removes_part_file() {
    let dir = temp_test_dir("anima-hub-badsha");
    let dest = dir.join("bad.bin");
    let payload = b"corrupted payload bytes".to_vec();
    let bad_sha = "0".repeat(64);
    let (url, server) = spawn_mock_http_server(payload.clone(), false);

    let err = download_file_resumable_impl(
        &url,
        &dest,
        payload.len() as u64,
        Some(&bad_sha),
        None,
        false,
        &CancellationToken::new(),
        |_| {},
    )
    .expect_err("bad sha256 must fail");

    server.join().expect("server thread");
    assert!(err.to_string().contains("SHA-256 mismatch"));
    assert!(!dest.exists());
    assert!(!part_path_for(&dest).exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn download_cancellation_preserves_partial_file() {
    let dir = temp_test_dir("anima-hub-cancel");
    let dest = dir.join("cancel.bin");
    let payload: Vec<u8> = vec![42u8; 2048];
    let expected_sha = sha256_hex(&payload);
    let (url, server) = spawn_mock_http_server(payload.clone(), true);

    let cancel = CancellationToken::new();
    let cancel_clone = cancel.clone();
    let outcome = download_file_resumable_impl(
        &url,
        &dest,
        payload.len() as u64,
        Some(&expected_sha),
        None,
        false,
        &cancel,
        move |p| {
            if p.downloaded > 0 {
                cancel_clone.cancel();
            }
        },
    )
    .expect("cancel should return Ok(Cancelled)");

    let _ = server.join();
    assert_eq!(outcome, DownloadOutcome::Cancelled);
    assert!(!dest.exists());
    let part = part_path_for(&dest);
    assert!(part.exists(), ".part file must be preserved for resume");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn download_without_sha256_completes_and_rejects_invalid_safetensors() {
    let dir = temp_test_dir("anima-hub-nosha");
    let dest = dir.join("custom.bin");
    let payload = b"unverified custom payload bytes".to_vec();
    let (url, server) = spawn_mock_http_server(payload.clone(), false);

    let outcome = download_file_resumable_impl(
        &url,
        &dest,
        0,
        None,
        None,
        false,
        &CancellationToken::new(),
        |_| {},
    )
    .expect("download without sha256 should succeed");
    server.join().expect("server thread");
    assert_eq!(outcome, DownloadOutcome::Completed);
    assert_eq!(fs::read(&dest).expect("read dest"), payload);

    let st_dest = dir.join("broken.safetensors");
    let (bad_url, bad_server) = spawn_mock_http_server(b"not a safetensors file".to_vec(), false);
    let err = download_file_resumable_impl(
        &bad_url,
        &st_dest,
        0,
        None,
        None,
        false,
        &CancellationToken::new(),
        |_| {},
    )
    .expect_err("corrupt safetensors must be rejected");
    bad_server.join().expect("bad server thread");
    assert!(err.to_string().contains("safetensors"));
    assert!(!st_dest.exists());
    assert!(!part_path_for(&st_dest).exists());
    let _ = fs::remove_dir_all(&dir);
}
