//! Generic REST client used by Quantar's remote/hardware backends.
//!
//! Nothing here knows about a particular vendor: callers describe the token
//! exchange, headers, payload and result layout, and this module performs the
//! HTTP work. Provider presets live in `quantum.remote_backends`.

use serde_json::Value as JsonValue;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct RemoteConfig {
    pub token: Option<String>,
    pub headers: Vec<(String, String)>,
    pub timeout_seconds: u64,
}

impl Default for RemoteConfig {
    fn default() -> Self {
        Self {
            token: None,
            headers: Vec::new(),
            timeout_seconds: 120,
        }
    }
}

fn agent(timeout: u64) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout)))
        .http_status_as_error(false)
        .build();
    ureq::Agent::new_with_config(config)
}

fn read_body(mut response: ureq::http::Response<ureq::Body>) -> Result<String, String> {
    let status = response.status().as_u16();
    let text = response
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("failed reading response body: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}: {text}"));
    }
    Ok(text)
}

fn parse_json(text: &str) -> Result<JsonValue, String> {
    if text.trim().is_empty() {
        return Ok(JsonValue::Null);
    }
    serde_json::from_str(text).map_err(|e| format!("invalid JSON response: {e}; body={text}"))
}

fn request_with_headers(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    payload: Option<&JsonValue>,
    timeout: u64,
) -> Result<String, String> {
    let client = agent(timeout);
    let upper = method.to_ascii_uppercase();
    let body = payload.cloned().unwrap_or(JsonValue::Null);
    // ureq's builder changes type for methods without a request body, so each
    // branch has to apply headers and send on its own.
    let response = match upper.as_str() {
        "POST" | "PUT" | "PATCH" => {
            let mut builder = match upper.as_str() {
                "POST" => client.post(url),
                "PUT" => client.put(url),
                _ => client.patch(url),
            };
            for (key, value) in headers {
                builder = builder.header(key.clone(), value.clone());
            }
            if payload.is_some() {
                builder.send_json(body).map_err(|e| format!("request failed: {e}"))?
            } else {
                builder.send(String::new()).map_err(|e| format!("request failed: {e}"))?
            }
        }
        "DELETE" => {
            let mut builder = client.delete(url);
            for (key, value) in headers {
                builder = builder.header(key.clone(), value.clone());
            }
            builder.call().map_err(|e| format!("request failed: {e}"))?
        }
        "HEAD" => {
            let mut builder = client.head(url);
            for (key, value) in headers {
                builder = builder.header(key.clone(), value.clone());
            }
            builder.call().map_err(|e| format!("request failed: {e}"))?
        }
        _ => {
            let mut builder = client.get(url);
            for (key, value) in headers {
                builder = builder.header(key.clone(), value.clone());
            }
            builder.call().map_err(|e| format!("request failed: {e}"))?
        }
    };
    read_body(response)
}

/// Perform an arbitrary JSON request. `headers_json` and `body_json` are JSON
/// strings, with an empty string meaning "none".
pub fn request(
    method: &str,
    url: &str,
    headers_json: &str,
    body_json: &str,
    timeout: u64,
) -> Result<String, String> {
    let headers = parse_headers(headers_json)?;
    let payload = if body_json.trim().is_empty() {
        None
    } else {
        Some(parse_json(body_json)?)
    };
    request_with_headers(method, url, &headers, payload.as_ref(), timeout)
}

pub fn parse_headers(headers_json: &str) -> Result<Vec<(String, String)>, String> {
    if headers_json.trim().is_empty() {
        return Ok(Vec::new());
    }
    let value = parse_json(headers_json)?;
    let mut headers = Vec::new();
    match value {
        JsonValue::Object(map) => {
            for (key, entry) in map {
                headers.push((key, stringify(&entry)));
            }
        }
        JsonValue::Array(items) => {
            for item in items {
                let pair = item.as_array().ok_or("headers entries must be [key, value]")?;
                if pair.len() != 2 {
                    return Err("headers entries must be [key, value]".to_string());
                }
                headers.push((stringify(&pair[0]), stringify(&pair[1])));
            }
        }
        _ => return Err("headers must be a JSON object or array".to_string()),
    }
    Ok(headers)
}

/// Exchange credentials for an access token.
///
/// `fields_json` is a JSON object of form fields. `style` is `"form"` (default)
/// or `"json"`. Any of `access_token`, `token`, `id_token` or `jwt` is accepted
/// in the response.
pub fn exchange_token(
    token_url: &str,
    fields_json: &str,
    style: &str,
    timeout: u64,
) -> Result<String, String> {
    let fields = parse_json(fields_json)?;
    let object = fields
        .as_object()
        .ok_or("token fields must be a JSON object")?;
    let headers = vec![
        (
            "Content-Type".to_string(),
            if style.eq_ignore_ascii_case("json") {
                "application/json"
            } else {
                "application/x-www-form-urlencoded"
            }
            .to_string(),
        ),
        ("Accept".to_string(), "application/json".to_string()),
    ];
    let response = if style.eq_ignore_ascii_case("json") {
        request_with_headers("POST", token_url, &headers, Some(&fields), timeout)?
    } else {
        let pairs: Vec<String> = object
            .iter()
            .map(|(key, value)| {
                format!("{}={}", urlencoding::encode(key), urlencoding::encode(&stringify(value)))
            })
            .collect();
        let body = pairs.join("&");
        let client = agent(timeout);
        let mut builder = client.post(token_url);
        for (key, value) in &headers {
            builder = builder.header(key.clone(), value.clone());
        }
        read_body(builder.send(body).map_err(|e| format!("token exchange failed: {e}"))?)?
    };
    let parsed = parse_json(&response)?;
    for key in ["access_token", "token", "id_token", "jwt"] {
        if let Some(value) = parsed.get(key).and_then(JsonValue::as_str) {
            return Ok(value.to_string());
        }
    }
    Err(format!("no token found in response: {response}"))
}

fn stringify(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        JsonValue::Null => String::new(),
        other => other.to_string(),
    }
}

/// Build the default headers for an authenticated request.
pub fn authorized_headers(config: &RemoteConfig) -> Vec<(String, String)> {
    let mut headers = vec![
        ("Content-Type".to_string(), "application/json".to_string()),
        ("Accept".to_string(), "application/json".to_string()),
    ];
    if let Some(token) = &config.token {
        headers.push(("Authorization".to_string(), format!("Bearer {token}")));
    }
    headers.extend(config.headers.clone());
    headers
}

/// Submit a job to a generic runtime endpoint and return the response body.
pub fn submit(config: &RemoteConfig, url: &str, payload: &JsonValue) -> Result<JsonValue, String> {
    let text = request_with_headers(
        "POST",
        url,
        &authorized_headers(config),
        Some(payload),
        config.timeout_seconds,
    )?;
    parse_json(&text)
}

/// Fetch a job's status or results.
pub fn get(config: &RemoteConfig, url: &str) -> Result<JsonValue, String> {
    let text = request_with_headers(
        "GET",
        url,
        &authorized_headers(config),
        None,
        config.timeout_seconds,
    )?;
    parse_json(&text)
}

/// Walk a dotted path such as `results.0.data.c.samples` through JSON.
pub fn json_path<'a>(value: &'a JsonValue, path: &str) -> Option<&'a JsonValue> {
    let mut current = value;
    for segment in path.split('.') {
        if segment.is_empty() {
            continue;
        }
        current = if let Ok(index) = segment.parse::<usize>() {
            current.get(index)?
        } else {
            current.get(segment)?
        };
    }
    Some(current)
}

fn collect_samples(value: &JsonValue, samples: &mut Vec<String>) {
    match value {
        JsonValue::Array(items) => {
            for item in items {
                if item.is_array() || item.is_object() {
                    collect_samples(item, samples);
                } else {
                    samples.push(normalize_sample(&stringify(item)));
                }
            }
        }
        JsonValue::Object(map) => {
            if let Some(list) = map.get("samples").and_then(JsonValue::as_array) {
                for item in list {
                    samples.push(normalize_sample(&stringify(item)));
                }
                return;
            }
            for (key, entry) in map {
                if key == "samples" || key == "counts" || key == "measurement_counts" {
                    if let JsonValue::Object(counts) = entry {
                        for (bitstring, count) in counts {
                            if let Some(number) = count.as_u64() {
                                for _ in 0..number.min(1_000_000) {
                                    samples.push(normalize_sample(bitstring));
                                }
                            }
                        }
                        continue;
                    }
                }
                if entry.is_array() || entry.is_object() {
                    collect_samples(entry, samples);
                }
            }
        }
        _ => {}
    }
}

/// Turn samples, hex integers or bitstrings into measurement counts.
///
/// `paths_json` is an optional JSON array of dotted paths to try in order.
/// Without it, common result layouts are probed automatically.
pub fn parse_counts(results: &JsonValue, shots: u32, paths_json: Option<&str>) -> Vec<(String, u32)> {
    let mut samples: Vec<String> = Vec::new();
    if let Some(paths) = paths_json.and_then(|text| serde_json::from_str::<Vec<String>>(text).ok()) {
        for path in paths {
            if let Some(found) = json_path(results, &path) {
                collect_samples(found, &mut samples);
                if !samples.is_empty() {
                    break;
                }
            }
        }
    } else {
        for path in [
            "results.0.data.c.samples",
            "results.0.data.samples",
            "results.0.samples",
            "data.c.samples",
            "data.samples",
            "samples",
            "",
        ] {
            if let Some(found) = json_path(results, path) {
                collect_samples(found, &mut samples);
                if !samples.is_empty() {
                    break;
                }
            }
        }
    }
    if samples.is_empty() && shots > 0 {
        collect_samples(results, &mut samples);
    }
    let mut counts: Vec<(String, u32)> = Vec::new();
    for sample in samples {
        match counts.iter_mut().find(|(key, _)| *key == sample) {
            Some((_, count)) => *count += 1,
            None => counts.push((sample, 1)),
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    counts
}

fn normalize_sample(text: &str) -> String {
    let trimmed = text.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        if let Ok(value) = u128::from_str_radix(hex, 16) {
            return format!("{value:b}");
        }
    }
    if trimmed.chars().all(|c| c == '0' || c == '1') {
        return trimmed.to_string();
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_common_sample_layouts() {
        let results = json!({"results": [{"data": {"c": {"samples": ["0x3", "00", "0x3"]}}}]});
        let counts = parse_counts(&results, 3, None);
        assert_eq!(counts, vec![("11".to_string(), 2), ("00".to_string(), 1)]);
    }

    #[test]
    fn parses_counts_object() {
        let results = json!({"counts": {"00": 2, "11": 3}});
        let counts = parse_counts(&results, 5, None);
        assert_eq!(counts, vec![("11".to_string(), 3), ("00".to_string(), 2)]);
    }
}
