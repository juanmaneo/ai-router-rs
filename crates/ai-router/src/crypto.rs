//! Key derivation and authenticated encryption for local router storage.

use ring::rand::SecureRandom;
use ring::{aead, hmac, rand};

const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const VERSION: u8 = 1;
const HKDF_SALT: &[u8] = b"ai-router-rs/auth/v1";
const TOKEN_CONTEXT: &[u8] = b"bearer-token";
const STORAGE_CONTEXT: &[u8] = b"storage-encryption";

/// A cryptographic operation failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CryptoError {
    /// The operating system's secure random source failed.
    #[error("secure random source failed")]
    Random(ring::error::Unspecified),
    /// AEAD sealing failed.
    #[error("authenticated encryption failed")]
    Seal(ring::error::Unspecified),
    /// The encrypted envelope is invalid or could not be authenticated.
    #[error("encrypted storage record is invalid")]
    Open(ring::error::Unspecified),
    /// The encrypted envelope uses an unknown version or has a truncated length.
    #[error("encrypted storage record has an unsupported format")]
    Format,
}

/// Derived symmetric key used only for encrypted local storage.
pub(crate) struct StorageKey([u8; KEY_LEN]);

/// Derives a client bearer token and an independent storage-encryption key.
pub(crate) fn derive_auth_keys(master_secret: &[u8]) -> (String, StorageKey) {
    let token_key = derive_key(master_secret, TOKEN_CONTEXT);
    let storage_key = derive_key(master_secret, STORAGE_CONTEXT);
    (hex(&token_key), StorageKey(storage_key))
}

/// HKDF-SHA256 (RFC 5869) for a single output block: `PRK = HMAC(salt, secret)`, then
/// `OKM = HMAC(PRK, info || 0x01)`. One SHA-256 block is exactly `KEY_LEN` bytes, so the
/// length checks of a general HKDF expand, which can only fail above 255 blocks, are not needed.
fn derive_key(master_secret: &[u8], context: &[u8]) -> [u8; KEY_LEN] {
    let salt = hmac::Key::new(hmac::HMAC_SHA256, HKDF_SALT);
    let pseudorandom_key = hmac::sign(&salt, master_secret);
    let expand_key = hmac::Key::new(hmac::HMAC_SHA256, pseudorandom_key.as_ref());
    let mut expand = hmac::Context::with_key(&expand_key);
    expand.update(context);
    expand.update(&[1]);
    let mut derived = [0_u8; KEY_LEN];
    derived.copy_from_slice(expand.sign().as_ref());
    derived
}

/// Seals one record with a fresh nonce and caller-provided associated data.
///
/// # Errors
///
/// Returns [`CryptoError::Random`] if no nonce can be generated, or
/// [`CryptoError::Seal`] if AEAD sealing fails.
pub(crate) fn seal(
    key: &StorageKey,
    associated_data: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, CryptoError> {
    let mut nonce_bytes = [0_u8; NONCE_LEN];
    // ring can only fail here on an OS RNG fault or an invalid key length, neither of which
    // a test can provoke; combinators keep those unreachable error paths free of `?` regions.
    rand::SystemRandom::new()
        .fill(&mut nonce_bytes)
        .map_err(CryptoError::Random)
        .and_then(|()| aead::UnboundKey::new(&aead::AES_256_GCM, &key.0).map_err(CryptoError::Seal))
        .and_then(|unbound| {
            let mut ciphertext = plaintext.to_vec();
            aead::LessSafeKey::new(unbound)
                .seal_in_place_append_tag(
                    aead::Nonce::assume_unique_for_key(nonce_bytes),
                    aead::Aad::from(associated_data),
                    &mut ciphertext,
                )
                .map_err(CryptoError::Seal)
                .map(|()| {
                    let mut envelope = Vec::with_capacity(1 + NONCE_LEN + ciphertext.len());
                    envelope.push(VERSION);
                    envelope.extend_from_slice(&nonce_bytes);
                    envelope.extend_from_slice(&ciphertext);
                    envelope
                })
        })
}

/// Opens an envelope produced by [`seal`].
///
/// # Errors
///
/// Returns [`CryptoError::Format`] for a malformed envelope, and [`CryptoError::Open`] when
/// the key or associated data does not match or the record was altered.
pub(crate) fn open(
    key: &StorageKey,
    associated_data: &[u8],
    envelope: &[u8],
) -> Result<Vec<u8>, CryptoError> {
    let Some((&VERSION, payload)) = envelope.split_first() else {
        return Err(CryptoError::Format);
    };
    let Some((&nonce_bytes, ciphertext)) = payload.split_first_chunk::<NONCE_LEN>() else {
        return Err(CryptoError::Format);
    };
    if ciphertext.len() < aead::MAX_TAG_LEN {
        return Err(CryptoError::Format);
    }
    aead::UnboundKey::new(&aead::AES_256_GCM, &key.0)
        .map_err(CryptoError::Open)
        .and_then(|unbound| {
            let mut plaintext = ciphertext.to_vec();
            aead::LessSafeKey::new(unbound)
                .open_in_place(
                    aead::Nonce::assume_unique_for_key(nonce_bytes),
                    aead::Aad::from(associated_data),
                    &mut plaintext,
                )
                .map_err(CryptoError::Open)
                .map(|opened| opened.to_vec())
        })
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(char::from(DIGITS[usize::from(byte >> 4)]));
        encoded.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    encoded
}

/// Decodes hex produced by [`hex`]. Odd length or a non-hex digit is a format error.
pub(crate) fn unhex(encoded: &[u8]) -> Result<Vec<u8>, CryptoError> {
    fn digit(byte: u8) -> Result<u8, CryptoError> {
        match byte {
            b'0'..=b'9' => Ok(byte - b'0'),
            b'a'..=b'f' => Ok(byte - b'a' + 10),
            b'A'..=b'F' => Ok(byte - b'A' + 10),
            _ => Err(CryptoError::Format),
        }
    }
    let (pairs, remainder) = encoded.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(CryptoError::Format);
    }
    pairs
        .iter()
        .map(|[high, low]| Ok((digit(*high)? << 4) | digit(*low)?))
        .collect()
}
