//! Hugging Face, for the pinned files a batch recipe lets modelpnt download
//! on the person's own machine. (docs/cloud-art.md)
//!
//! One request shape reaches the network: a file of a repository at one
//! full commit, `/{repo}/resolve/{revision}/{path}`, each part checked
//! before it is a URL. The person's key goes to `huggingface.co` and to no
//! other host: large files are answered with a redirect to a download host,
//! and that redirect is followed here, one hop at a time, without the key.
//! Error bodies are never read: a refusal is its status code, turned into
//! one sentence that names the file and never the key.
use std::{io::Read, time::Duration};

use anyhow::{Result, anyhow, bail, ensure};

use crate::{
    http,
    recipe::Fetch,
    settings::{KeyProblem, Settings},
};

const API: &str = "https://huggingface.co";
/// A stand-in on this machine, for tests. Anything else is refused.
const OVERRIDE: &str = "MODELPNT_HUGGINGFACE_API";
/// The download hosts Hugging Face redirects large files to. They are sent
/// no key; a redirect anywhere else is refused.
const DOWNLOAD_HOSTS: &[&str] = &[".huggingface.co", ".hf.co"];
/// Redirects followed for one file before giving up.
const HOPS: usize = 5;
/// A connection that sends nothing for this long has stalled.
const STALL: Duration = Duration::from_secs(60);

/// What the person is told when no key is configured: the two commands
/// that set one. An agent is told only that a key needs the person.
pub fn key_missing() -> anyhow::Error {
    KeyProblem(
        "no Hugging Face key is configured: set one with `modelpnt secret set HF_TOKEN` and name it with \
         `modelpnt config set huggingface --key-store HF_TOKEN`"
            .into(),
    )
    .into()
}

/// Whether a Hugging Face key is configured. Never which, never its value.
pub fn key_configured(settings: &Settings) -> bool {
    settings.get("HF_TOKEN").is_some()
}

/// The page where a person asks for access to a gated repository.
pub fn repository_page(repo: &str) -> String {
    format!("{API}/{repo}")
}

/// `scheme://authority` of an absolute URL, lower-cased, and what follows.
fn origin(url: &str) -> Option<(String, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    (!authority.is_empty()).then(|| {
        (
            format!("{}://{}", scheme.to_ascii_lowercase(), authority.to_ascii_lowercase()),
            &rest[end..],
        )
    })
}

/// Where a redirect leads, and whether the key may go with it.
#[derive(Debug, PartialEq)]
struct Hop {
    url: String,
    /// True only for Hugging Face's own origin.
    with_key: bool,
}

/// The path of the one request this client makes, refused unless every
/// part is what a pinned file's is.
fn resolve_path(file: &Fetch) -> Result<String> {
    let plain = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    let repo_ok = file
        .repo
        .split_once('/')
        .is_some_and(|(owner, name)| plain(owner) && plain(name) && !owner.starts_with('.') && !name.starts_with('.'));
    let revision_ok = file.revision.len() == 40
        && file
            .revision
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    ensure!(
        repo_ok && revision_ok && file.path.len() <= 500 && file.path.split('/').all(plain),
        "invalid Hugging Face file"
    );
    Ok(format!("/{}/resolve/{}/{}", file.repo, file.revision, file.path))
}

/// One sentence for a refusal from Hugging Face itself.
fn refusal(status: u16, file: &Fetch) -> anyhow::Error {
    match status {
        401 => KeyProblem(
            "Hugging Face did not accept the key: it is missing or wrong. Set it again with `modelpnt secret set \
             HF_TOKEN`"
                .into(),
        )
        .into(),
        403 => anyhow!(
            "access to the gated repository {} has not been granted to this key: request it at {}",
            file.repo,
            repository_page(&file.repo)
        ),
        404 => anyhow!(
            "the pinned file {} does not exist in {} at revision {}",
            file.path,
            file.repo,
            file.revision
        ),
        other => anyhow!("Hugging Face HTTP {other}"),
    }
}

pub struct Hub {
    /// Hugging Face's origin, or the stand-in's.
    base: String,
    on_this_machine: bool,
    /// `Bearer …`, sent to `base` and nowhere else.
    auth: String,
    agent: ureq::Agent,
}

/// A file's bytes, arriving.
pub struct Download {
    /// The offset the first byte has in the file: what was asked for, or
    /// 0 when the server sent the whole file instead.
    pub start: u64,
    /// The whole file's size, when the server said.
    pub total: Option<u64>,
    response: ureq::http::Response<ureq::Body>,
}

/// What asking for a file from some byte onwards gave.
pub enum Opened {
    Bytes(Download),
    /// Nothing lies at or past that byte: the file ends before it.
    PastEnd,
}

impl Download {
    /// The bytes, as a stream: a file of any size is never held in memory.
    pub fn reader(&mut self) -> impl Read + '_ {
        self.response.body_mut().as_reader()
    }
}

impl Hub {
    pub fn new(settings: &Settings) -> Result<Hub> {
        let token = settings.get("HF_TOKEN").ok_or_else(key_missing)?;
        // The key goes into one header: nothing that could end it early.
        if !token.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(KeyProblem("the Hugging Face key is not a plain token".into()).into());
        }
        let (base, on_this_machine) = match settings.get(OVERRIDE) {
            None => (API.to_string(), false),
            Some(url) => {
                crate::provider::loopback_base(url, OVERRIDE)?;
                let (base, rest) = origin(url).ok_or_else(|| anyhow!("{OVERRIDE} must name this machine"))?;
                ensure!(
                    rest.trim_end_matches('/').is_empty(),
                    "{OVERRIDE} is an origin, without a path"
                );
                (base, true)
            }
        };
        // No overall limit: a large file takes as long as it takes, and the
        // caller stops reading when its own time is up. A silent connection
        // is dropped.
        Ok(Hub {
            base,
            on_this_machine,
            auth: format!("Bearer {token}"),
            agent: http::streaming(STALL, on_this_machine),
        })
    }

    /// Where a redirect from `current` leads. The key goes on only when
    /// the next request is to Hugging Face's own origin again; a download
    /// host gets none; any other host is refused.
    fn hop(&self, current: &str, location: &str) -> Result<Hop> {
        let refuse = || anyhow!("Hugging Face redirected the download somewhere unexpected: nothing was sent there");
        ensure!(
            !location.is_empty() && location.len() <= 4096 && location.bytes().all(|b| b.is_ascii_graphic()),
            refuse()
        );
        let (here, _) = origin(current).ok_or_else(refuse)?;
        // A path on the same host stays where it is.
        if location.starts_with('/') && !location.starts_with("//") {
            return Ok(Hop {
                url: format!("{here}{location}"),
                with_key: here == self.base,
            });
        }
        let (there, _) = origin(location).ok_or_else(refuse)?;
        let authority = there.split_once("://").map_or("", |(_, authority)| authority);
        ensure!(!authority.contains('@'), refuse());
        if there == self.base {
            return Ok(Hop {
                url: location.to_string(),
                with_key: true,
            });
        }
        let allowed = if self.on_this_machine {
            // Tests: another stand-in on this machine plays the download host.
            crate::provider::loopback_base(location, OVERRIDE).is_ok()
        } else {
            // HTTPS on the default port, to a host under a known suffix.
            there.starts_with("https://")
                && !authority.contains(':')
                && DOWNLOAD_HOSTS.iter().any(|suffix| authority.ends_with(suffix))
        };
        ensure!(allowed, refuse());
        Ok(Hop {
            url: location.to_string(),
            with_key: false,
        })
    }

    /// Ask for a file and follow its redirects by hand. Gives the final
    /// response, and whether it came from Hugging Face's own origin.
    fn ask(
        &self,
        method: &str,
        file: &Fetch,
        from: u64,
        follow: bool,
    ) -> Result<(ureq::http::Response<ureq::Body>, bool)> {
        let mut hop = Hop {
            url: format!("{}{}", self.base, resolve_path(file)?),
            with_key: true,
        };
        for _ in 0..=HOPS {
            let mut request = if method == "HEAD" {
                self.agent.head(&hop.url)
            } else {
                self.agent.get(&hop.url)
            };
            if hop.with_key {
                request = request.header("Authorization", &self.auth);
            }
            if from > 0 {
                request = request.header("Range", format!("bytes={from}-"));
            }
            // The library's own error can quote a URL: it is not passed on.
            let response = request
                .call()
                .map_err(|_| anyhow!("the Hugging Face download failed or stalled"))?;
            let status = response.status().as_u16();
            if !follow || !matches!(status, 301 | 302 | 303 | 307 | 308) {
                return Ok((response, hop.with_key));
            }
            let location = response
                .headers()
                .get("location")
                .and_then(|value| value.to_str().ok())
                .unwrap_or_default();
            hop = self.hop(&hop.url, location)?;
        }
        bail!("Hugging Face redirected the download too many times")
    }

    /// Only a separate download host may see the delegated URL. The
    /// authenticated request and its bearer stay on this machine.
    pub(crate) fn download_link(&self, file: &Fetch) -> Result<String> {
        let (reply, _) = self.ask("GET", file, 0, false)?;
        ensure!(
            matches!(reply.status().as_u16(), 301 | 302 | 303 | 307 | 308),
            "no direct link"
        );
        let location = reply
            .headers()
            .get("location")
            .and_then(|h| h.to_str().ok())
            .unwrap_or_default();
        let hop = self.hop(&self.base, location)?;
        ensure!(
            !hop.with_key && !self.on_this_machine && !hop.url.contains('\\'),
            "no external HTTPS link"
        );
        Ok(hop.url)
    }

    /// Start downloading a pinned file from byte `from`.
    pub fn open(&self, file: &Fetch, from: u64) -> Result<Opened> {
        let (response, ours) = self.ask("GET", file, from, true)?;
        let status = response.status().as_u16();
        let header = |name: &str| response.headers().get(name).and_then(|value| value.to_str().ok());
        let (start, total) = match status {
            200 => (0, header("content-length").and_then(|n| n.parse().ok())),
            206 => {
                // `bytes START-END/TOTAL`
                let range = header("content-range")
                    .and_then(|text| text.strip_prefix("bytes "))
                    .and_then(|text| text.split_once('/'))
                    .ok_or_else(|| anyhow!("the Hugging Face download answered a range it did not describe"))?;
                let start = range.0.split_once('-').and_then(|(start, _)| start.parse().ok());
                ensure!(
                    start == Some(from),
                    "the Hugging Face download answered a range that was not asked for"
                );
                (from, range.1.parse().ok())
            }
            416 if from > 0 => return Ok(Opened::PastEnd),
            _ if ours => return Err(refusal(status, file)),
            other => bail!("the Hugging Face download host answered HTTP {other}"),
        };
        Ok(Opened::Bytes(Download { start, total, response }))
    }

    /// A file's size, asked of Hugging Face alone with no body and no
    /// redirect followed; None when it does not say.
    pub fn size(&self, file: &Fetch) -> Result<Option<u64>> {
        let (response, _) = self.ask("HEAD", file, 0, false)?;
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
                .and_then(|n| n.parse::<u64>().ok())
        };
        match response.status().as_u16() {
            200 => Ok(header("content-length")),
            // A large file's redirect carries its size.
            301 | 302 | 303 | 307 | 308 => Ok(header("x-linked-size")),
            status => Err(refusal(status, file)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::standin::{self, Reply, Request};

    const TOKEN: &str = "hf_sentinel_token_never_to_be_seen";

    fn file() -> Fetch {
        Fetch {
            input: "dino/model.safetensors".into(),
            repo: "owner/gated-model".into(),
            revision: "0123456789abcdef0123456789abcdef01234567".into(),
            path: "sub/model.safetensors".into(),
            sha256: Some("a".repeat(64)),
            blob: None,
        }
    }

    fn hub(base: &str) -> Hub {
        Hub::new(&Settings::from_pairs(&[("HF_TOKEN", TOKEN), (OVERRIDE, base)])).unwrap()
    }

    fn real() -> Hub {
        Hub {
            base: API.to_string(),
            on_this_machine: false,
            auth: format!("Bearer {TOKEN}"),
            agent: http::direct(STALL, true),
        }
    }

    fn open(hub: &Hub, from: u64) -> Download {
        match hub.open(&file(), from).unwrap() {
            Opened::Bytes(download) => download,
            Opened::PastEnd => panic!("past the end"),
        }
    }

    fn read(mut download: Download) -> Vec<u8> {
        let mut bytes = Vec::new();
        download.reader().read_to_end(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn only_a_pinned_files_own_path_reaches_a_url() {
        assert_eq!(
            resolve_path(&file()).unwrap(),
            "/owner/gated-model/resolve/0123456789abcdef0123456789abcdef01234567/sub/model.safetensors"
        );
        let with = |change: &dyn Fn(&mut Fetch)| {
            let mut file = file();
            change(&mut file);
            resolve_path(&file)
        };
        assert!(with(&|f| f.repo = "owner".into()).is_err());
        assert!(with(&|f| f.repo = "../owner/x".into()).is_err());
        assert!(with(&|f| f.repo = "owner/x?y".into()).is_err());
        assert!(with(&|f| f.repo = "owner/..".into()).is_err());
        assert!(with(&|f| f.revision = "main".into()).is_err());
        assert!(with(&|f| f.path = "../x".into()).is_err());
        assert!(with(&|f| f.path = "/x".into()).is_err());
        assert!(with(&|f| f.path = "a\\b".into()).is_err());
        assert!(with(&|f| f.path = "a b".into()).is_err());
        assert!(with(&|f| f.path = "a/%2e%2e/b".into()).is_err());
    }

    #[test]
    fn the_override_names_this_machine_and_a_key_is_required() {
        assert!(
            Hub::new(&Settings::from_pairs(&[
                ("HF_TOKEN", TOKEN),
                (OVERRIDE, "https://example.com")
            ]))
            .is_err()
        );
        assert!(
            Hub::new(&Settings::from_pairs(&[
                ("HF_TOKEN", TOKEN),
                (OVERRIDE, "http://127.0.0.1:9/x")
            ]))
            .is_err()
        );
        assert!(
            Hub::new(&Settings::from_pairs(&[
                ("HF_TOKEN", TOKEN),
                (OVERRIDE, "http://127.0.0.1@example.com")
            ]))
            .is_err()
        );
        assert_eq!(hub("http://127.0.0.1:9/").base, "http://127.0.0.1:9");
        let missing = Hub::new(&Settings::from_pairs(&[])).err().unwrap();
        assert!(missing.is::<KeyProblem>());
        let text = missing.to_string();
        assert!(text.contains("modelpnt secret set HF_TOKEN"), "{text}");
        assert!(
            text.contains("modelpnt config set huggingface --key-store HF_TOKEN"),
            "{text}"
        );
        assert!(!text.contains('\n'));
        assert!(
            Hub::new(&Settings::from_pairs(&[("HF_TOKEN", "two words")]))
                .err()
                .unwrap()
                .is::<KeyProblem>()
        );
        assert!(!key_configured(&Settings::from_pairs(&[("HF_TOKEN", "")])));
        assert!(key_configured(&Settings::from_pairs(&[("HF_TOKEN", "x")])));
    }

    #[test]
    fn a_redirect_keeps_the_key_only_on_hugging_faces_own_origin() {
        let hub = real();
        let first = "https://huggingface.co/owner/model/resolve/abc/model.safetensors";
        let to = |location: &str| hub.hop(first, location);
        // A path on Hugging Face itself: small files are served this way.
        assert_eq!(
            to("/api/resolve-cache/models/owner/model/abc/config.json").unwrap(),
            Hop {
                url: "https://huggingface.co/api/resolve-cache/models/owner/model/abc/config.json".into(),
                with_key: true
            }
        );
        assert!(to("https://huggingface.co/other").unwrap().with_key);
        assert!(to("https://HuggingFace.co/other").unwrap().with_key);
        // A download host: followed, with no key.
        for cdn in [
            "https://cdn-lfs.huggingface.co/repos/ab/cd/ef?X-Amz-Signature=1",
            "https://cdn-lfs-us-1.hf.co/repos/ab/cd/ef?Signature=1",
            "https://cas-bridge.xethub.hf.co/xet-bridge-us/ab/cd?sig=1",
        ] {
            let hop = to(cdn).unwrap();
            assert!(!hop.with_key && hop.url == cdn, "{cdn}");
            // And a path on that host stays there, still without the key.
            let onward = hub.hop(cdn, "/elsewhere").unwrap();
            assert!(!onward.with_key && onward.url.starts_with("https://c"), "{cdn}");
        }
        // Anything else is refused, in a sentence that quotes no address.
        for bad in [
            "http://cdn-lfs.huggingface.co/x",
            "http://huggingface.co/x",
            "https://example.com/x",
            "https://huggingface.co.example.com/x",
            "https://nothuggingface.co/x",
            "https://evilhf.co/x",
            "https://huggingface.co@example.com/x",
            "https://user:pass@cdn-lfs.huggingface.co/x",
            "https://cdn-lfs.huggingface.co:8443/x",
            "https://huggingface.co:444/x",
            "//example.com/x",
            "ftp://cdn-lfs.hf.co/x",
            "relative/path",
            "https://cdn-lfs.hf.co/x y",
            "",
        ] {
            let error = to(bad).unwrap_err().to_string();
            assert!(error.contains("unexpected"), "{bad}: {error}");
            assert!(bad.is_empty() || !error.contains(bad), "{error}");
        }
    }

    /// The header that carries the key reaches Hugging Face's stand-in and
    /// never the second host a redirect names.
    #[test]
    fn the_key_never_follows_a_redirect_to_another_host() {
        let (cdn, cdn_seen) = standin::serve(|request: &Request| {
            let body = b"0123456789".to_vec();
            match request.header("range").and_then(|r| r.strip_prefix("bytes=")) {
                Some(range) => {
                    let from: usize = range.trim_end_matches('-').parse().unwrap();
                    if from >= body.len() {
                        return Reply::new(416);
                    }
                    Reply::new(206)
                        .header("Content-Range", &format!("bytes {from}-9/10"))
                        .body(&body[from..])
                }
                None => Reply::new(200).body(&body),
            }
        });
        let target = format!("{cdn}/repos/ab/cd?X-Signature=signed");
        let (hf, hf_seen) = standin::serve(move |request: &Request| {
            if request.header("authorization") != Some(&format!("Bearer {TOKEN}")) {
                return Reply::new(401);
            }
            Reply::new(302)
                .header("Location", &target)
                .header("X-Linked-Size", "10")
        });
        let hub = hub(&hf);
        assert_eq!(read(open(&hub, 0)), b"0123456789");
        let resumed = open(&hub, 4);
        assert_eq!((resumed.start, resumed.total), (4, Some(10)));
        assert_eq!(read(resumed), b"456789");
        assert_eq!(hub.size(&file()).unwrap(), Some(10));
        // Asking from the file's end is an answer, not a failure.
        assert!(matches!(hub.open(&file(), 10).unwrap(), Opened::PastEnd));

        let hf_seen = hf_seen.lock().unwrap();
        assert_eq!(hf_seen.len(), 4);
        assert_eq!(
            hf_seen[0].path,
            "/owner/gated-model/resolve/0123456789abcdef0123456789abcdef01234567/sub/model.safetensors"
        );
        assert_eq!(hf_seen[2].method, "HEAD");
        assert!(hf_seen.iter().all(|r| r.header("authorization").is_some()));
        // The download host was asked each time but for the size probe,
        // each time without the key in any header, and with the range.
        let cdn_seen = cdn_seen.lock().unwrap();
        assert_eq!(cdn_seen.len(), 3);
        for request in cdn_seen.iter() {
            assert_eq!(request.path, "/repos/ab/cd?X-Signature=signed");
            assert!(request.header("authorization").is_none(), "{:?}", request.headers);
            assert!(
                request.headers.iter().all(|(_, value)| !value.contains(TOKEN)),
                "{:?}",
                request.headers
            );
        }
        assert_eq!(cdn_seen[1].header("range"), Some("bytes=4-"));
    }

    #[test]
    fn refusals_are_one_safe_sentence_each() {
        for (status, words, key_problem) in [
            (401, vec!["did not accept the key", "missing or wrong"], true),
            (
                403,
                vec![
                    "access to the gated repository owner/gated-model has not been granted",
                    "https://huggingface.co/owner/gated-model",
                ],
                false,
            ),
            (
                404,
                vec![
                    "the pinned file sub/model.safetensors does not exist",
                    "at revision 0123456789abcdef",
                ],
                false,
            ),
            (500, vec!["Hugging Face HTTP 500"], false),
        ] {
            let (hf, _) = standin::serve(move |_: &Request| {
                Reply::new(status).body(format!("secret body with {TOKEN} and private-account-name").as_bytes())
            });
            let hub = hub(&hf);
            for error in [hub.open(&file(), 0).err().unwrap(), hub.size(&file()).err().unwrap()] {
                assert_eq!(error.is::<KeyProblem>(), key_problem, "{status}");
                let text = format!("{error:#}");
                for word in &words {
                    assert!(text.contains(word), "{status}: {text}");
                }
                assert!(!text.contains('\n') && !text.contains(TOKEN) && !text.contains("private-account"));
                assert!(!text.contains("127.0.0.1"), "{text}");
            }
        }
        // A download host's refusal is not Hugging Face's verdict on the key.
        let (cdn, _) = standin::serve(|_: &Request| Reply::new(403));
        let (hf, _) = standin::serve(move |_: &Request| Reply::new(302).header("Location", &format!("{cdn}/x")));
        let error = hub(&hf).open(&file(), 0).err().unwrap().to_string();
        assert_eq!(error, "the Hugging Face download host answered HTTP 403");
        // A redirect that never ends, or leaves this machine, is refused.
        let (looping, seen) = standin::serve(|_: &Request| Reply::new(302).header("Location", "/again"));
        let error = hub(&looping).open(&file(), 0).err().unwrap().to_string();
        assert!(error.contains("too many times"), "{error}");
        assert_eq!(seen.lock().unwrap().len(), HOPS + 1);
        let (away, _) = standin::serve(|_: &Request| Reply::new(302).header("Location", "https://example.com/steal"));
        let error = hub(&away).open(&file(), 0).err().unwrap().to_string();
        assert!(
            error.contains("unexpected") && !error.contains("example.com"),
            "{error}"
        );
    }
}
