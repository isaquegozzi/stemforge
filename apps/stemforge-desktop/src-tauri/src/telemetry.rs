//! Fixed 64-byte little-endian binary telemetry wire format for 60 Hz Tauri IPC streaming.
//!
//! Layout (`TELEMETRY_PACKET_BYTES = 64`):
//! - `[0..8]`   `track_id: u64` (little-endian)
//! - `[8..16]`  `playhead_frame: u64` (little-endian)
//! - `[16..20]` `flags: u32` (little-endian; bit 0 = `is_playing`)
//! - `[20..24]` `underrun_count: u32` (little-endian, saturating at `u32::MAX`)
//! - `[24..56]` `stem_peaks: [[f32; 2]; 4]` (Drums L/R, Bass L/R, Other L/R, Vocals L/R, LE)
//! - `[56..64]` `master_peaks: [f32; 2]` (Master L/R, LE)

use stemforge_core::AudioTelemetry;

/// Exact size in bytes of the little-endian binary telemetry packet.
pub const TELEMETRY_PACKET_BYTES: usize = 64;

const FLAG_IS_PLAYING: u32 = 1 << 0;

#[inline]
fn write_bytes<const N: usize>(
    dst: &mut [u8; TELEMETRY_PACKET_BYTES],
    offset: usize,
    src: [u8; N],
) {
    if let Some(slice) = dst.get_mut(offset..offset + N) {
        slice.copy_from_slice(&src);
    }
}

#[inline]
fn read_bytes<const N: usize>(src: &[u8; TELEMETRY_PACKET_BYTES], offset: usize) -> [u8; N] {
    src.get(offset..offset + N)
        .and_then(|slice| <[u8; N]>::try_from(slice).ok())
        .unwrap_or([0u8; N])
}

/// Encode an [`AudioTelemetry`] snapshot into the frozen 64-byte little-endian wire packet.
#[must_use]
pub fn encode_telemetry_packet(telemetry: &AudioTelemetry) -> [u8; TELEMETRY_PACKET_BYTES] {
    let mut out = [0u8; TELEMETRY_PACKET_BYTES];

    let playhead_u64 = u64::try_from(telemetry.playhead_frame).unwrap_or(u64::MAX);
    let flags = if telemetry.is_playing {
        FLAG_IS_PLAYING
    } else {
        0
    };
    let underruns_u32 = telemetry.underrun_count.min(u64::from(u32::MAX)) as u32;

    write_bytes(&mut out, 0, telemetry.track_id.to_le_bytes());
    write_bytes(&mut out, 8, playhead_u64.to_le_bytes());
    write_bytes(&mut out, 16, flags.to_le_bytes());
    write_bytes(&mut out, 20, underruns_u32.to_le_bytes());

    for (stem_idx, pair) in telemetry.stem_peaks.iter().enumerate() {
        let base = 24 + stem_idx * 8;
        write_bytes(&mut out, base, pair[0].to_le_bytes());
        write_bytes(&mut out, base + 4, pair[1].to_le_bytes());
    }

    write_bytes(&mut out, 56, telemetry.master_peaks[0].to_le_bytes());
    write_bytes(&mut out, 60, telemetry.master_peaks[1].to_le_bytes());

    out
}

/// Decode a frozen 64-byte little-endian binary telemetry packet back into [`AudioTelemetry`].
#[must_use]
pub fn decode_telemetry_packet(bytes: &[u8; TELEMETRY_PACKET_BYTES]) -> AudioTelemetry {
    let track_id = u64::from_le_bytes(read_bytes::<8>(bytes, 0));
    let playhead_u64 = u64::from_le_bytes(read_bytes::<8>(bytes, 8));
    let playhead_frame = usize::try_from(playhead_u64).unwrap_or(usize::MAX);
    let flags = u32::from_le_bytes(read_bytes::<4>(bytes, 16));
    let underrun_count = u64::from(u32::from_le_bytes(read_bytes::<4>(bytes, 20)));

    let mut stem_peaks = [[0.0_f32; 2]; 4];
    for (stem_idx, pair) in stem_peaks.iter_mut().enumerate() {
        let base = 24 + stem_idx * 8;
        pair[0] = f32::from_le_bytes(read_bytes::<4>(bytes, base));
        pair[1] = f32::from_le_bytes(read_bytes::<4>(bytes, base + 4));
    }

    let master_peaks = [
        f32::from_le_bytes(read_bytes::<4>(bytes, 56)),
        f32::from_le_bytes(read_bytes::<4>(bytes, 60)),
    ];

    AudioTelemetry {
        track_id,
        playhead_frame,
        is_playing: (flags & FLAG_IS_PLAYING) != 0,
        stem_peaks,
        master_peaks,
        underrun_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_packet_round_trips_byte_for_byte_at_exact_offsets() {
        let sample = AudioTelemetry {
            track_id: 0x0102_0304_0506_0708,
            playhead_frame: 123_456_789,
            is_playing: true,
            stem_peaks: [[0.11, 0.22], [0.33, 0.44], [0.55, 0.66], [0.77, 0.88]],
            master_peaks: [0.91, 0.99],
            underrun_count: 42,
        };

        let bytes = encode_telemetry_packet(&sample);
        assert_eq!(bytes.len(), TELEMETRY_PACKET_BYTES);

        assert_eq!(&bytes[0..8], &sample.track_id.to_le_bytes());
        assert_eq!(&bytes[8..16], &(sample.playhead_frame as u64).to_le_bytes());
        assert_eq!(&bytes[16..20], &1u32.to_le_bytes());
        assert_eq!(&bytes[20..24], &42u32.to_le_bytes());
        assert_eq!(&bytes[24..28], &0.11_f32.to_le_bytes());
        assert_eq!(&bytes[28..32], &0.22_f32.to_le_bytes());
        assert_eq!(&bytes[32..36], &0.33_f32.to_le_bytes());
        assert_eq!(&bytes[36..40], &0.44_f32.to_le_bytes());
        assert_eq!(&bytes[40..44], &0.55_f32.to_le_bytes());
        assert_eq!(&bytes[44..48], &0.66_f32.to_le_bytes());
        assert_eq!(&bytes[48..52], &0.77_f32.to_le_bytes());
        assert_eq!(&bytes[52..56], &0.88_f32.to_le_bytes());
        assert_eq!(&bytes[56..60], &0.91_f32.to_le_bytes());
        assert_eq!(&bytes[60..64], &0.99_f32.to_le_bytes());

        let decoded = decode_telemetry_packet(&bytes);
        assert_eq!(decoded, sample);
    }

    #[test]
    fn telemetry_packet_saturates_underrun_count_and_clears_playing_flag() {
        let sample = AudioTelemetry {
            track_id: 7,
            playhead_frame: 0,
            is_playing: false,
            stem_peaks: [[0.0; 2]; 4],
            master_peaks: [0.0; 2],
            underrun_count: u64::from(u32::MAX) + 500,
        };

        let bytes = encode_telemetry_packet(&sample);
        assert_eq!(&bytes[16..20], &0u32.to_le_bytes());
        assert_eq!(&bytes[20..24], &u32::MAX.to_le_bytes());

        let decoded = decode_telemetry_packet(&bytes);
        assert!(!decoded.is_playing);
        assert_eq!(decoded.underrun_count, u64::from(u32::MAX));
    }
}
