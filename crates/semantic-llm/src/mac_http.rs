//! HTTPS on macOS with `NSURLSession`, which keeps the connection open and uses the certificates and
//! the proxy of the system.

use std::sync::mpsc;
use std::time::Duration;

use block2::RcBlock;
use core_types::CoreError;
use objc2::rc::Retained;
use objc2_foundation::{
    NSData, NSError, NSHTTPURLResponse, NSMutableURLRequest, NSString, NSURLResponse, NSURLSession,
    NSURLSessionConfiguration, NSURL,
};

type Answer = Result<(u16, Vec<u8>), String>;

/// Keeps nothing on the disk: no cache, no cookies, no passwords.
pub(crate) struct HttpsSession(Retained<NSURLSession>);

impl HttpsSession {
    pub(crate) fn new() -> Self {
        let config = NSURLSessionConfiguration::ephemeralSessionConfiguration();
        Self(NSURLSession::sessionWithConfiguration(&config))
    }

    /// Sends one request and waits for the answer. `headers` holds `Name: value` lines.
    pub(crate) fn send(
        &self,
        url: &str,
        post: bool,
        headers: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Result<(u16, Vec<u8>), CoreError> {
        let url = NSURL::URLWithString(&NSString::from_str(url))
            .ok_or_else(|| CoreError::InvalidFormat("invalid address".into()))?;
        let request = NSMutableURLRequest::requestWithURL(&url);
        request.setTimeoutInterval(timeout.as_secs_f64());
        request.setHTTPMethod(&NSString::from_str(if post { "POST" } else { "GET" }));
        for (name, value) in headers.lines().filter_map(|l| l.split_once(':')) {
            let (name, value) = (NSString::from_str(name.trim()), NSString::from_str(value.trim()));
            request.setValue_forHTTPHeaderField(Some(&value), &name);
        }
        if post {
            request.setHTTPBody(Some(&NSData::with_bytes(body)));
        }

        let (tx, rx) = mpsc::channel::<Answer>();
        let done = RcBlock::new(
            move |data: *mut NSData, response: *mut NSURLResponse, error: *mut NSError| {
                // SAFETY: Each is null or an object that lives during the call.
                let answer = unsafe {
                    match (error.as_ref(), response.as_ref()) {
                        (Some(error), _) => Err(error.localizedDescription().to_string()),
                        (None, Some(response)) => {
                            let status = response
                                .downcast_ref::<NSHTTPURLResponse>()
                                .map_or(0, |r| r.statusCode());
                            let body = data.as_ref().map(NSData::to_vec).unwrap_or_default();
                            Ok((u16::try_from(status).unwrap_or(0), body))
                        }
                        (None, None) => Err("no answer".to_string()),
                    }
                };
                let _ = tx.send(answer);
            },
        );
        // SAFETY: The block may run on any thread: it only owns the sending end of the channel.
        let task = unsafe { self.0.dataTaskWithRequest_completionHandler(&request, &done) };
        task.resume();
        match rx.recv_timeout(timeout) {
            Ok(answer) => answer.map_err(|e| CoreError::Platform(format!("HTTPS: {e}"))),
            Err(_) => {
                task.cancel();
                Err(CoreError::Platform("HTTPS: no answer in time".into()))
            }
        }
    }
}

impl Drop for HttpsSession {
    fn drop(&mut self) {
        self.0.invalidateAndCancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the internet"]
    fn reads_a_page_over_https() {
        let session = HttpsSession::new();
        let limit = Duration::from_secs(20);
        let headers = "Accept: application/json\r\nUser-Agent: test\r\n";
        let (status, body) =
            session.send("https://api.github.com:443/zen", false, headers, &[], limit).unwrap();
        assert!(status == 200 || status == 403, "{status}");
        assert!(!body.is_empty());
        assert!(session.send("https://no.such.host.invalid/", false, "", &[], limit).is_err());
    }
}
