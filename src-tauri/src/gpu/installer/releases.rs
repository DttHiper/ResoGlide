//! Only numeric releases from NVIDIA's redistribution index can form installer URLs.
use super::{
    CUDNN, Downloads, INVALID, Installer, LEGACY_CUDNN, Reply, TOOLKIT_12, TOOLKIT_13, Variant,
};
use reqwest::blocking::Client;
use std::{io::Read, time::Duration};

type Release = [u32; 3];
const BASE: &str = "https://developer.download.nvidia.com/compute";

fn version([major, minor, patch]: Release) -> String {
    format!("{major}.{minor}.{patch}")
}

fn candidates(index: &str, floor: Release) -> Vec<Release> {
    let mut releases: Vec<_> = index
        .split(['\'', '"'])
        .filter_map(|s| {
            let label = s.strip_prefix("redistrib_")?.strip_suffix(".json")?;
            let v = semver::Version::parse(label).ok()?;
            let release = [
                v.major.try_into().ok()?,
                v.minor.try_into().ok()?,
                v.patch.try_into().ok()?,
            ];
            (release[0] == floor[0] && release >= floor && label == version(release))
                .then_some(release)
        })
        .collect();
    releases.sort_unstable();
    releases.dedup();
    releases.reverse();
    releases
}

fn metadata(client: &Client, url: &str) -> Reply<String> {
    const LIMIT: u64 = 2 * 1024 * 1024;
    let response = client.get(url).send().map_err(|_| "network")?;
    if response.status() != reqwest::StatusCode::OK {
        return Err("network".into());
    }
    let mut text = String::new();
    response
        .take(LIMIT + 1)
        .read_to_string(&mut text)
        .map_err(|_| "network")?;
    if text.len() as u64 > LIMIT {
        return Err(INVALID.into());
    }
    Ok(text)
}

pub(super) fn url(part: &str, release: Release) -> String {
    let v = version(release);
    if part == "toolkit" {
        let arch = if release[0] == 12 {
            "windows"
        } else {
            "windows_x86_64"
        };
        format!("{BASE}/cuda/{v}/network_installers/cuda_{v}_{arch}_network.exe")
    } else {
        let arch = if release == [9, 10, 2] {
            "windows"
        } else {
            "windows_x86_64"
        };
        format!("{BASE}/cudnn/{v}/local_installers/cudnn_{v}_{arch}.exe")
    }
}

fn resolve(client: &Client, base: &Installer, major: u32) -> Reply<(Release, u64)> {
    let toolkit = base.part == "toolkit";
    let product = if toolkit { "cuda" } else { "cudnn" };
    let root = format!("{BASE}/{product}/redist/");
    let index = metadata(client, &root)?;
    for release in candidates(&index, base.release).into_iter().take(8) {
        if !toolkit {
            let manifest = metadata(
                client,
                &format!("{root}redistrib_{}.json", version(release)),
            )?;
            let data: serde_json::Value = serde_json::from_str(&manifest).map_err(|_| INVALID)?;
            let windows = &data["cudnn"]["windows-x86_64"];
            if !windows[format!("cuda{major}")]["relative_path"].is_string() {
                continue;
            }
        }
        let response = client
            .head(url(base.part, release))
            .send()
            .map_err(|_| "network")?;
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            continue;
        }
        if response.status() != reqwest::StatusCode::OK {
            return Err("network".into());
        }
        let size = response
            .headers()
            .get(reqwest::header::CONTENT_LENGTH)
            .and_then(|h| h.to_str().ok()?.parse::<u64>().ok())
            .ok_or(INVALID)?;
        let limit = if toolkit { 128 << 20 } else { 4u64 << 30 };
        if !(1..=limit).contains(&size) || (release == base.release && size != base.bytes) {
            return Err(INVALID.into());
        }
        return Ok((release, size));
    }
    Err(INVALID.into())
}

pub(in crate::gpu) fn latest(mut plan: Downloads) -> Reply<Downloads> {
    if plan.toolkit == 0 && plan.cudnn == 0 {
        return Ok(plan);
    }
    let client = Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|_| "network")?;
    let major = plan.variant.target().number();
    if plan.toolkit > 0 {
        let base = if plan.variant == Variant::Cuda13 {
            &TOOLKIT_13
        } else {
            &TOOLKIT_12
        };
        let (release, size) = resolve(&client, base, major)?;
        plan.toolkit_release = Some(release);
        plan.toolkit = size;
    }
    if plan.cudnn > 0 {
        let (release, size) = if plan.cudnn_release == Some(LEGACY_CUDNN.release) {
            (LEGACY_CUDNN.release, LEGACY_CUDNN.bytes)
        } else {
            resolve(&client, &CUDNN, major)?
        };
        plan.cudnn_release = Some(release);
        plan.cudnn = size;
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selects_numeric_stable_releases_in_the_supported_family() {
        let index = r#"<a href='redistrib_13.6.1.json'><a href="redistrib_13.10.0.json">
        <a href='redistrib_13.5.0.json'><a href='redistrib_14.0.0.json'>
        <a href='redistrib_13.11.0-rc.1.json'><a href='../../redistrib_13.12.0.json'>"#;
        assert_eq!(candidates(index, [13, 5, 1]), [[13, 10, 0], [13, 6, 1]]);
        for item in [TOOLKIT_12, TOOLKIT_13, LEGACY_CUDNN, CUDNN] {
            assert_eq!(url(item.part, item.release), item.url);
        }
    }
    #[test]
    #[ignore = "queries NVIDIA metadata only"]
    fn live_windows_releases() {
        for variant in [Variant::Cuda13, Variant::Cuda12] {
            let plan = latest(Downloads {
                variant,
                toolkit: 1,
                cudnn: 1,
                runtime: 0,
                cuda_version: None,
                toolkit_release: None,
                cudnn_release: None,
            })
            .unwrap();
            println!("{plan:?}");
            assert_eq!(plan.toolkit_release.unwrap()[0], variant.target().number());
            assert_eq!(plan.cudnn_release.unwrap()[0], 9);
        }
    }
}
