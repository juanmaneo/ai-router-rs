//! Key derivation and authenticated encryption for local router storage.

use ring::rand::SecureRandom;
use ring::{aead, hkdf, hmac, rand};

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
    /// HKDF could not derive a key.
    #[error("authentication key derivation failed")]
    KeyDerivation(ring::error::Unspecified),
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
    /// The encrypted envelope's nonce field is not the expected width.
    #[error("encrypted storage record nonce is malformed")]
    Nonce(#[source] std::array::TryFromSliceError),
}

/// Derived symmetric key used only for encrypted local storage.
pub(crate) struct StorageKey([u8; KEY_LEN]);

/// Derives a client bearer token and an independent storage-encryption key.
///
/// # Errors
///
/// Returns [`CryptoError::KeyDerivation`] if HKDF cannot produce a key.
pub(crate) fn derive_auth_keys(master_secret: &[u8]) -> Result<(String, StorageKey), CryptoError> {
    let token_key = derive_key(master_secret, TOKEN_CONTEXT)?;
    let storage_key = derive_key(master_secret, STORAGE_CONTEXT)?;
    Ok((hex(&token_key), StorageKey(storage_key)))
}

fn derive_key(master_secret: &[u8], context: &[u8]) -> Result<[u8; KEY_LEN], CryptoError> {
    let salt = hkdf::Salt::new(hkdf::HKDF_SHA256, HKDF_SALT);
    let pseudorandom_key = salt.extract(master_secret);
    let info = [context];
    let output = pseudorandom_key
        .expand(&info, hmac::HMAC_SHA256)
        .map_err(CryptoError::KeyDerivation)?;
    let mut derived = [0_u8; KEY_LEN];
    output
        .fill(&mut derived)
        .map_err(CryptoError::KeyDerivation)?;
    Ok(derived)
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
    rand::SystemRandom::new()
        .fill(&mut nonce_bytes)
        .map_err(CryptoError::Random)?;
    let unbound = aead::UnboundKey::new(&aead::AES_256_GCM, &key.0).map_err(CryptoError::Seal)?;
    let sealing_key = aead::LessSafeKey::new(unbound);
    let mut ciphertext = plaintext.to_vec();
    sealing_key
        .seal_in_place_append_tag(
            aead::Nonce::assume_unique_for_key(nonce_bytes),
            aead::Aad::from(associated_data),
            &mut ciphertext,
        )
        .map_err(CryptoError::Seal)?;

    let mut envelope = Vec::with_capacity(1 + NONCE_LEN + ciphertext.len());
    envelope.push(VERSION);
    envelope.extend_from_slice(&nonce_bytes);
    envelope.extend_from_slice(&ciphertext);
    Ok(envelope)
}

/// Opens an envelope produced by [`seal`].
///
/// # Errors
///
/// Returns [`CryptoError::Format`] or [`CryptoError::Nonce`] for a malformed envelope, and
/// [`CryptoError::Open`] when the key or associated data does not match or the record was altered.
pub(crate) fn open(
    key: &StorageKey,
    associated_data: &[u8],
    envelope: &[u8],
) -> Result<Vec<u8>, CryptoError> {
    let minimum_len = 1 + NONCE_LEN + aead::MAX_TAG_LEN;
    if envelope.len() < minimum_len || envelope.first() != Some(&VERSION) {
        return Err(CryptoError::Format);
    }
    let payload = &envelope[1..];
    let (raw_nonce, ciphertext) = payload.split_at(NONCE_LEN);
    let nonce_bytes = <[u8; NONCE_LEN]>::try_from(raw_nonce).map_err(CryptoError::Nonce)?;
    let unbound = aead::UnboundKey::new(&aead::AES_256_GCM, &key.0).map_err(CryptoError::Open)?;
    let opening_key = aead::LessSafeKey::new(unbound);
    let mut plaintext = ciphertext.to_vec();
    let opened = opening_key
        .open_in_place(
            aead::Nonce::assume_unique_for_key(nonce_bytes),
            aead::Aad::from(associated_data),
            &mut plaintext,
        )
        .map_err(CryptoError::Open)?;
    Ok(opened.to_vec())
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
