//! MiniCPM-V 4.7 35B-A3B backend (opt-in) for Tandem.
//!
//! This crate is new and additive: no existing H3-Image crate, kernel or CLI
//! path depends on it. It holds the model constants, checkpoint byte
//! accounting and the W4A16 layout helpers that the MiniCPM engine prototype
//! and its unit tests build on.
pub mod accounting;
pub mod config;
pub mod w4a16;
