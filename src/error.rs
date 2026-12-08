use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("model not found at {0} (run tools/export.py)")]
    MissingModel(String),

    #[error("invalid model: {0}")]
    InvalidModel(String),

    #[error("audio error: {0}")]
    Audio(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),

    #[error("gpu error ({backend}): {message}")]
    Gpu { backend: &'static str, message: String },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
