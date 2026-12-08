use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::Deserialize;

use crate::error::Result;

#[derive(Debug, Deserialize)]
struct VocabFile {
    pieces: Vec<String>,
    special: Vec<i32>,
}

pub struct Detokenizer {
    pieces: Vec<Vec<u8>>,
    special: HashSet<i32>,
    piece_to_id: HashMap<String, i32>,
}

impl Detokenizer {
    pub fn load(folder: impl AsRef<Path>) -> Result<Self> {
        let path = folder.as_ref().join("vocab.json");
        let text = std::fs::read_to_string(path)?;
        let vocab: VocabFile = serde_json::from_str(&text)?;
        let special: HashSet<i32> = vocab.special.into_iter().collect();
        let mut pieces = Vec::with_capacity(vocab.pieces.len());
        let mut piece_to_id = HashMap::with_capacity(vocab.pieces.len());
        for (idx, piece) in vocab.pieces.into_iter().enumerate() {
            piece_to_id.entry(piece.clone()).or_insert(idx as i32);
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    pieces.push(vec![b]);
                    continue;
                }
            }
            pieces.push(piece.replace('\u{2581}', " ").into_bytes());
        }
        Ok(Self {
            pieces,
            special,
            piece_to_id,
        })
    }

    pub fn token_id(&self, piece: &str) -> Option<i32> {
        self.piece_to_id.get(piece).copied()
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut out = Vec::with_capacity(ids.len() * 6);
        for &id in ids {
            if id >= 0 && (id as usize) < self.pieces.len() && !self.special.contains(&id) {
                out.extend_from_slice(&self.pieces[id as usize]);
            }
        }
        let mut text = String::from_utf8_lossy(&out).into_owned();
        if text.starts_with(' ') {
            text.remove(0);
        }
        text.trim().to_string()
    }
}
