use hmac::{Hmac, Mac};

type Sha256 = Hmac<sha2_0_10::Sha256>;

/// HMAC-SHA256 of `message` under `key`, per RFC 2104.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut mac =
        Sha256::new_from_slice(key).expect("HMAC accepts keys of any length, this cannot fail");
    mac.update(message);
    mac.finalize().into_bytes().into()
}

#[cfg(test)]
mod tests {
    use super::hmac_sha256;

    fn hex(bytes: [u8; 32]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn rfc4231_case1() {
        // RFC 4231 test case 1: key = 20 x 0x0b, data = "Hi There".
        let key = [0x0b; 20];
        assert_eq!(
            hex(hmac_sha256(&key, b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
    }

    #[test]
    fn rfc4231_case2() {
        // RFC 4231 test case 2: key = "Jefe", data = "what do ya want for nothing?"
        assert_eq!(
            hex(hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }
}
