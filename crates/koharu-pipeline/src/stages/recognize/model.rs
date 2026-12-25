use image::DynamicImage;
use koharu_ml::{hayai_ocr::HayaiOcr, manga_ocr_cpt::MangaOcrCptFlex};
use koharu_runtime::Device;
use serde::{Deserialize, Serialize};
use strum::{Display, VariantArray};

use super::paddle_ocr_vl::PaddleOcrVl;

/// The recognizers, by id in the section and by name.
#[derive(
    Clone, Copy, Debug, Default, Display, Eq, Hash, PartialEq, Serialize, Deserialize, VariantArray,
)]
#[serde(rename_all = "kebab-case")]
#[derive(specta::Type)]
pub enum Recognizer {
    #[strum(to_string = "Manga OCR CPT-flex")]
    MangaOcrCptFlex,
    #[default]
    #[strum(to_string = "Hayai OCR")]
    HayaiOcr,
    #[strum(to_string = "PaddleOCR-VL")]
    PaddleOcrVl,
}

impl Recognizer {
    /// The language it reads, as a BCP 47 tag: `und` for one that reads
    /// several and doesn't say which.
    pub(super) fn language(self) -> &'static str {
        match self {
            Self::MangaOcrCptFlex => "ja",
            Self::HayaiOcr | Self::PaddleOcrVl => "und",
        }
    }
}

/// A recognizer, loaded.
pub(super) enum Model {
    /// One on libtorch, which reads on the GPU thread.
    Torch(Box<dyn Recognize + Send>),
    /// The one on llama.cpp, which reads on a thread of its own.
    PaddleOcrVl(PaddleOcrVl),
}

pub(super) trait Recognize {
    /// Each image's text, in order.
    fn inference(&self, images: &[DynamicImage]) -> anyhow::Result<Vec<String>>;
}

impl Recognize for MangaOcrCptFlex {
    fn inference(&self, images: &[DynamicImage]) -> anyhow::Result<Vec<String>> {
        MangaOcrCptFlex::inference(self, images)
    }
}

impl Recognize for HayaiOcr {
    fn inference(&self, images: &[DynamicImage]) -> anyhow::Result<Vec<String>> {
        HayaiOcr::inference(self, images)
    }
}

pub(super) async fn load(model: Recognizer, device: &'static Device) -> anyhow::Result<Model> {
    Ok(match model {
        Recognizer::MangaOcrCptFlex => Model::Torch(Box::new(MangaOcrCptFlex::load(device).await?)),
        Recognizer::HayaiOcr => Model::Torch(Box::new(HayaiOcr::load(device).await?)),
        Recognizer::PaddleOcrVl => Model::PaddleOcrVl(PaddleOcrVl::load().await?),
    })
}
