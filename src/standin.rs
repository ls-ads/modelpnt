//! Stand-ins on this machine for the services tests talk to: a small HTTP
//! server that answers from a closure and remembers every request, and a
//! Cloud Storage bucket built on it. Nothing here reaches a network.
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    sync::{Arc, Mutex},
    thread,
};

use serde_json::{Value, json};

#[derive(Clone, Debug, Default)]
pub(crate) struct Request {
    pub method: String,
    /// The path with its query, as sent.
    pub path: String,
    /// Names lower-cased.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }
}

pub(crate) struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Reply {
    pub fn new(status: u16) -> Reply {
        Reply {
            status,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    pub fn header(mut self, name: &str, value: &str) -> Reply {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    pub fn body(mut self, bytes: &[u8]) -> Reply {
        self.body = bytes.to_vec();
        self
    }

    pub fn json(self, value: &Value) -> Reply {
        self.body(value.to_string().as_bytes())
    }
}

pub(crate) type Seen = Arc<Mutex<Vec<Request>>>;

/// Serve on a free loopback port. Gives the origin, `http://127.0.0.1:PORT`,
/// and every request received so far.
pub(crate) fn serve(answer: impl Fn(&Request) -> Reply + Send + 'static) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            if reader.read_line(&mut first).is_err() || first.trim().is_empty() {
                continue;
            }
            let mut request = Request::default();
            let mut length = 0;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    let name = name.trim().to_ascii_lowercase();
                    if name == "content-length" {
                        length = value.trim().parse().unwrap();
                    }
                    request.headers.push((name, value.trim().to_string()));
                }
            }
            request.body = vec![0; length];
            reader.read_exact(&mut request.body).unwrap();
            let mut words = first.split_whitespace();
            request.method = words.next().unwrap().to_string();
            request.path = words.next().unwrap().to_string();
            let reply = answer(&request);
            let head_only = request.method == "HEAD";
            log.lock().unwrap().push(request);
            let mut head = format!(
                "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
                reply.status,
                reply.body.len()
            );
            for (name, value) in &reply.headers {
                head += &format!("{name}: {value}\r\n");
            }
            // A client that stopped listening is its own test's business.
            let _ = stream.write_all(format!("{head}\r\n").as_bytes());
            if !head_only {
                let _ = stream.write_all(&reply.body);
            }
        }
    });
    (url, seen)
}

/// An open upload: the object's name, its metadata and the bytes so far.
type Session = (String, BTreeMap<String, String>, Vec<u8>);

/// What a stand-in bucket holds and was asked.
#[derive(Default)]
pub(crate) struct BucketState {
    /// Object name (with its prefix) to bytes and custom metadata.
    pub objects: BTreeMap<String, (Vec<u8>, BTreeMap<String, String>)>,
    /// Open upload sessions, by id.
    sessions: BTreeMap<String, Session>,
    /// `METHOD PATH`, with the `Content-Range` of an upload's piece.
    pub asked: Vec<String>,
    /// Every header value received, to search for what must not be there.
    pub header_values: Vec<String>,
    /// Record a finished upload one byte short, as a faulty store would.
    pub corrupt: bool,
    /// Forget every open session once, as Cloud Storage does after a week.
    pub drop_sessions: bool,
}

impl BucketState {
    /// Put an object there as an earlier, verified upload left it.
    pub fn stage(&mut self, name: &str, bytes: &[u8], metadata: &[(&str, &str)]) {
        let metadata = metadata.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        self.objects.insert(name.to_string(), (bytes.to_vec(), metadata));
    }

    pub fn count(&self, start: &str) -> usize {
        self.asked.iter().filter(|line| line.starts_with(start)).count()
    }
}

fn unescape(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            out.push(u8::from_str_radix(&text[i + 1..i + 3], 16).unwrap());
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

/// A Cloud Storage stand-in for one bucket: describe, delete and resumable
/// uploads, as `storage::Bucket` asks for them.
pub(crate) fn bucket() -> (String, Arc<Mutex<BucketState>>) {
    let state = Arc::new(Mutex::new(BucketState::default()));
    let shared = state.clone();
    let origin: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let own = origin.clone();
    let (url, _) = serve(move |request: &Request| {
        let mut state = shared.lock().unwrap();
        let range = request.header("content-range").unwrap_or_default().to_string();
        state.asked.push(
            format!("{} {} {range}", request.method, request.path)
                .trim()
                .to_string(),
        );
        state
            .header_values
            .extend(request.headers.iter().map(|(_, value)| value.clone()));
        let (path, query) = request.path.split_once('?').unwrap_or((&request.path, ""));
        let param = |name: &str| {
            query
                .split('&')
                .filter_map(|pair| pair.split_once('='))
                .find(|(key, _)| *key == name)
                .map(|(_, value)| unescape(value))
        };
        if let Some(id) = param("upload_id") {
            if std::mem::take(&mut state.drop_sessions) {
                state.sessions.clear();
            }
            let Some((name, metadata, mut bytes)) = state.sessions.get(&id).cloned() else {
                return Reply::new(404);
            };
            let (span, total) = range.strip_prefix("bytes ").unwrap().split_once('/').unwrap();
            let total: usize = total.parse().unwrap();
            if span != "*" {
                let start: usize = span.split_once('-').unwrap().0.parse().unwrap();
                assert_eq!(start, bytes.len(), "a piece starts where the last ended");
                bytes.extend_from_slice(&request.body);
            }
            if bytes.len() == total {
                state.sessions.remove(&id);
                if state.corrupt {
                    bytes.pop();
                }
                state.objects.insert(name, (bytes, metadata));
                return Reply::new(200).json(&json!({}));
            }
            let reply = Reply::new(308);
            let stored = bytes.len();
            state.sessions.insert(id, (name, metadata, bytes));
            return match stored {
                0 => reply,
                n => reply.header("Range", &format!("bytes=0-{}", n - 1)),
            };
        }
        assert!(
            request
                .header("authorization")
                .is_some_and(|a| a.starts_with("Bearer ")),
            "every request but an upload's pieces is signed"
        );
        if request.method == "POST" && param("uploadType").as_deref() == Some("resumable") {
            let name = param("name").unwrap();
            let asked: Value = serde_json::from_slice(&request.body).unwrap();
            let metadata = asked["metadata"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
                .collect();
            let id = format!("session-{}", state.sessions.len() + state.asked.len());
            state.sessions.insert(id.clone(), (name, metadata, Vec::new()));
            let location = format!("{}{}&upload_id={id}", own.lock().unwrap(), request.path);
            return Reply::new(200).header("Location", &location);
        }
        if request.method == "POST" && param("uploadType").as_deref() == Some("media") {
            state
                .objects
                .insert(param("name").unwrap(), (request.body.clone(), BTreeMap::new()));
            return Reply::new(200).json(&json!({}));
        }
        // A copy inside the bucket: .../o/FROM/rewriteTo/b/BUCKET/o/TO.
        if let Some((from, to)) = path.split_once("/rewriteTo/") {
            assert_eq!(request.method, "POST");
            // As the real API does: a copy's body is JSON metadata or nothing.
            if request
                .header("content-type")
                .is_some_and(|kind| kind != "application/json")
            {
                return Reply::new(400);
            }
            let from = unescape(from.rsplit('/').next().unwrap());
            let to = unescape(to.rsplit('/').next().unwrap());
            return match state.objects.get(&from).cloned() {
                Some(object) => {
                    state.objects.insert(to, object);
                    Reply::new(200).json(&json!({"done": true}))
                }
                None => Reply::new(404),
            };
        }
        let name = unescape(path.rsplit('/').next().unwrap());
        match request.method.as_str() {
            "GET" if param("alt").as_deref() == Some("media") => match state.objects.get(&name) {
                Some((bytes, _)) => Reply::new(200).body(bytes),
                None => Reply::new(404),
            },
            "GET" => match state.objects.get(&name) {
                Some((bytes, metadata)) => {
                    Reply::new(200).json(&json!({"size": bytes.len().to_string(), "metadata": metadata}))
                }
                None => Reply::new(404),
            },
            "DELETE" => {
                state.objects.remove(&name);
                Reply::new(204)
            }
            _ => Reply::new(400),
        }
    });
    *origin.lock().unwrap() = url.clone();
    (url, state)
}
