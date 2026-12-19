//! Which CUDA compute capability a rented GPU has, and whether a recipe's
//! pinned build can run on it.
//!
//! A PyTorch wheel carries kernels for a fixed list of GPU architectures
//! (`torch.cuda.get_arch_list()`: `sm_80`, `sm_86`, `sm_90`, ...). On a card
//! newer than that list it imports, warns, and fails at the first kernel:
//! torch 2.6.0 from the cu124 index stops at `sm_90`, and an RTX 50 or
//! RTX PRO Blackwell card is `sm_120`. A batch recipe that pins such a build
//! says where its list ends (`[batch] max_cuda_capability = 9.0`), and a run
//! of it is placed only on a card known to be no newer.
//!
//! The recipe states the build's limit; this file is the one place that
//! knows the hardware. A provider's catalog gives a card's name and nothing
//! of its architecture, so the names are read here. A card this table does
//! not know is never given to a recipe that states a limit: a new
//! generation has to be added here before such a recipe can land on it.

/// A compute capability as tenths: 8.6 is 86, 12.0 is 120.
pub type Capability = u32;

/// Series: words a RunPod GPU type's id has when the card is of that
/// family, whatever follows them (`GeForce RTX 50` is the start of
/// `GeForce RTX 5090`). The capabilities here and below are NVIDIA's own
/// (https://developer.nvidia.com/cuda/gpus).
const SERIES: &[(&str, Capability)] = &[
    // Blackwell.
    ("Blackwell", 120),
    ("RTX PRO", 120),
    ("GeForce RTX 50", 120),
    // Ada Lovelace.
    ("Ada", 89),
    ("GeForce RTX 40", 89),
    // Ampere.
    ("GeForce RTX 30", 86),
    ("RTX A", 86),
    // Turing.
    ("GeForce RTX 20", 75),
];

/// Models: a data-center card's own name, matched as a whole word, so `A40`
/// is not found in `RTX A4000` nor `L4` in `L40S`.
const MODELS: &[(&str, Capability)] = &[
    ("B200", 100),
    ("H100", 90),
    ("H200", 90),
    ("L4", 89),
    ("L40", 89),
    ("L40S", 89),
    ("A10", 86),
    ("A16", 86),
    // A30 is the A100's chip (GA100), not the A40's.
    ("A30", 80),
    ("A40", 86),
    ("A100", 80),
    ("T4", 75),
    ("V100", 70),
];

/// The capability of the card a RunPod GPU type names, or None for one
/// this table does not know.
pub fn of(gpu: &str) -> Option<Capability> {
    let gpu = gpu.to_ascii_lowercase();
    let find = |table: &[(&str, Capability)], whole: bool| {
        table
            .iter()
            .find(|(word, _)| has_word(&gpu, &word.to_ascii_lowercase(), whole))
            .map(|(_, capability)| *capability)
    };
    find(SERIES, false).or_else(|| find(MODELS, true))
}

/// Whether `word` is in `text` at the start of a word and, when `whole`,
/// ends with that word too.
fn has_word(text: &str, word: &str, whole: bool) -> bool {
    let apart = |neighbour: Option<char>| neighbour.is_none_or(|c| !c.is_ascii_alphanumeric());
    text.match_indices(word).any(|(at, _)| {
        apart(text[..at].chars().next_back()) && (!whole || apart(text[at + word.len()..].chars().next()))
    })
}

/// `9.0` as a capability. None for anything that is not MAJOR.MINOR.
pub fn parse(text: &str) -> Option<Capability> {
    let (major, minor) = text.trim().split_once('.')?;
    let digits = |part: &str| !part.is_empty() && part.len() <= 2 && part.bytes().all(|b| b.is_ascii_digit());
    if !digits(major) || minor.len() != 1 || !digits(minor) {
        return None;
    }
    Some(major.parse::<u32>().ok()? * 10 + minor.parse::<u32>().ok()?)
}

pub fn text(capability: Capability) -> String {
    format!("{}.{}", capability / 10, capability % 10)
}

/// Whether a build whose architecture list ends at `limit` runs on the card
/// `gpu` names. It does on every card of the same major generation or an
/// older one: torch itself counts a build compatible with a card when the
/// build has an architecture of the card's major version, so a build that
/// ends at 8.6 runs on an 8.9 card, and one that ends at 9.0 does not run
/// on 10.0 or 12.0. A card that is not known does not qualify.
pub fn admits(limit: Capability, gpu: &str) -> bool {
    of(gpu).is_some_and(|card| card / 10 <= limit / 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cards_generation_is_read_from_its_name_and_never_guessed() {
        for (gpu, capability) in [
            ("NVIDIA GeForce RTX 5090", 120),
            ("NVIDIA GeForce RTX 5080", 120),
            ("NVIDIA RTX PRO 4000 Blackwell", 120),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 120),
            ("RTX PRO 6000", 120),
            ("NVIDIA B200", 100),
            ("NVIDIA H100 80GB HBM3", 90),
            ("NVIDIA H200", 90),
            // Three generations whose names differ by a word.
            ("NVIDIA RTX 4000 Ada Generation", 89),
            ("NVIDIA RTX A4000", 86),
            ("NVIDIA RTX 5000 Ada Generation", 89),
            ("NVIDIA GeForce RTX 4090", 89),
            ("NVIDIA GeForce RTX 4080 SUPER", 89),
            ("NVIDIA L4", 89),
            ("NVIDIA L40S", 89),
            ("NVIDIA GeForce RTX 3090 Ti", 86),
            ("NVIDIA RTX A6000", 86),
            ("NVIDIA A40", 86),
            ("NVIDIA A30", 80),
            ("NVIDIA RTX 6000 Ada Generation", 89),
            ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 120),
            ("NVIDIA H100 NVL", 90),
            ("NVIDIA A100 80GB PCIe", 80),
            ("NVIDIA A100-SXM4-80GB", 80),
            ("Tesla V100-SXM2-16GB", 70),
            ("nvidia geforce rtx 3070", 86),
        ] {
            assert_eq!(of(gpu), Some(capability), "{gpu}");
        }
        // A card nobody has entered is not known, whatever it resembles.
        for gpu in [
            "NVIDIA GeForce RTX 6090",
            "NVIDIA R500",
            "AMD Instinct MI300X",
            "NVIDIA L400",
            "",
        ] {
            assert_eq!(of(gpu), None, "{gpu}");
        }
    }

    #[test]
    fn a_build_runs_on_its_own_generations_and_on_no_newer_or_unknown_card() {
        assert_eq!(
            (parse("9.0"), parse("8.6"), parse("12.0")),
            (Some(90), Some(86), Some(120))
        );
        for bad in ["9", "9.", ".0", "9.00", "nine", "9.0.1", "-9.0", ""] {
            assert_eq!(parse(bad), None, "{bad}");
        }
        assert_eq!(text(90), "9.0");
        // torch 2.6.0 cu124 ends at sm_90.
        assert!(admits(90, "NVIDIA GeForce RTX 4090") && admits(90, "NVIDIA H100 PCIe"));
        assert!(!admits(90, "NVIDIA RTX PRO 4000 Blackwell") && !admits(90, "NVIDIA GeForce RTX 5090"));
        assert!(!admits(90, "NVIDIA B200"));
        // A build that ends at 8.6 runs on an 8.9 card, not on a 9.0 one.
        assert!(admits(86, "NVIDIA L4") && !admits(86, "NVIDIA H100 PCIe"));
        // Unknown is not admitted: a limit is never met by a guess.
        assert!(!admits(90, "NVIDIA GeForce RTX 6090"));
        assert!(admits(120, "NVIDIA GeForce RTX 5090"));
    }
}
