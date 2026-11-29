//! RouterBase: one gateway-wide service key, read from the environment at
//! startup (`gateway.auth.static_key_env`). When it is configured the auth
//! middleware compares the bearer against it and never reads Postgres, so a
//! Postgres outage cannot fail inference.

use chrono::Utc;

use crate::{
    constants::{DEFAULT_ORGANIZATION, DEFAULT_WORKSPACE},
    key::TensorZeroApiKey,
    postgres::KeyInfo,
};

pub struct StaticServiceKey {
    cache_key: String,
    key_info: KeyInfo,
}

impl StaticServiceKey {
    /// Reads and parses the key in `var`. The error never contains the key.
    pub fn from_env(var: &str) -> Result<Self, String> {
        let raw = std::env::var(var).map_err(|_| {
            format!("`gateway.auth.static_key_env` names `{var}`, which is not set")
        })?;
        Self::new(raw.trim()).map_err(|e| format!("`{var}` (gateway.auth.static_key_env): {e}"))
    }

    pub fn new(raw: &str) -> Result<Self, String> {
        let key = TensorZeroApiKey::parse(raw).map_err(|e| e.to_string())?;
        Ok(Self {
            cache_key: key.cache_key(),
            key_info: KeyInfo {
                public_id: key.get_public_id().to_owned(),
                organization: DEFAULT_ORGANIZATION.to_owned(),
                workspace: DEFAULT_WORKSPACE.to_owned(),
                description: Some("gateway.auth.static_key_env".to_owned()),
                created_at: Utc::now(),
                disabled_at: None,
            },
        })
    }

    /// `Some` when `presented` is the configured key. Compares the public id
    /// and the SHA-256 of the secret part in constant time.
    pub fn check(&self, presented: &TensorZeroApiKey) -> Option<KeyInfo> {
        let presented = presented.cache_key();
        let (a, b) = (self.cache_key.as_bytes(), presented.as_bytes());
        let diff = a
            .iter()
            .zip(b)
            .fold(u8::from(a.len() != b.len()), |acc, (x, y)| acc | (x ^ y));
        (diff == 0).then(|| self.key_info.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "sk-t0-abcdefghijkl-0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL";

    #[test]
    fn accepts_only_the_configured_key() {
        let static_key = StaticServiceKey::new(KEY).unwrap();
        let ok = static_key.check(&TensorZeroApiKey::parse(KEY).unwrap());
        assert_eq!(ok.unwrap().public_id, "abcdefghijkl");

        let other_secret = "sk-t0-abcdefghijkl-0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKM";
        assert!(
            static_key
                .check(&TensorZeroApiKey::parse(other_secret).unwrap())
                .is_none()
        );
        let other_id = "sk-t0-abcdefghijkm-0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL";
        assert!(
            static_key
                .check(&TensorZeroApiKey::parse(other_id).unwrap())
                .is_none()
        );
    }

    #[test]
    fn a_malformed_key_fails_without_echoing_it() {
        let err = StaticServiceKey::new("sk-t0-short-secretvalue")
            .err()
            .unwrap();
        assert!(!err.contains("secretvalue"), "{err}");
    }
}
