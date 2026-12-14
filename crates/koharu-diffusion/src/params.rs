use std::path::PathBuf;

use image::{GrayImage, RgbImage};

/// How the VAE lays out its latents; unset, sd.cpp reads it from the model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VaeFormat {
    Flux2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scheduler {
    Discrete,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SampleMethod {
    Euler,
    /// DPM-Solver++(2M).
    DpmPp2m,
}

/// A model's files and Koharu's settings for it, set one by one as
/// `OpenOptions` is. Whatever is left unset keeps sd.cpp's own default.
#[derive(Clone, Debug)]
pub struct ContextParams {
    pub(crate) model: Option<PathBuf>,
    pub(crate) diffusion_model: PathBuf,
    pub(crate) llm: Option<PathBuf>,
    pub(crate) llm_vision: Option<PathBuf>,
    pub(crate) embeddings: Vec<(String, PathBuf)>,
    pub(crate) vae: Option<PathBuf>,
    pub(crate) vae_format: Option<VaeFormat>,
    pub(crate) device: Option<String>,
    pub(crate) mmap: bool,
    pub(crate) int8: bool,
}

impl ContextParams {
    /// The model whose denoiser is `diffusion_model`.
    pub fn new(diffusion_model: impl Into<PathBuf>) -> Self {
        Self {
            model: None,
            diffusion_model: diffusion_model.into(),
            llm: None,
            llm_vision: None,
            embeddings: Vec::new(),
            vae: None,
            vae_format: None,
            device: None,
            mmap: false,
            int8: false,
        }
    }

    /// A checkpoint or diffusers folder the text encoder comes from, and the
    /// VAE when none is set.
    pub fn model(mut self, path: impl Into<PathBuf>) -> Self {
        self.model = Some(path.into());
        self
    }

    /// The language model that encodes the prompt.
    pub fn llm(mut self, path: impl Into<PathBuf>) -> Self {
        self.llm = Some(path.into());
        self
    }

    /// The text encoder's vision projector, for a model whose text encoder
    /// reads its condition images, such as Qwen-Image 2.1's Qwen3-VL.
    pub fn llm_vision(mut self, path: impl Into<PathBuf>) -> Self {
        self.llm_vision = Some(path.into());
        self
    }

    /// Textual inversions, each a word a prompt names it by and its file.
    pub fn embeddings(mut self, embeddings: Vec<(String, PathBuf)>) -> Self {
        self.embeddings = embeddings;
        self
    }

    pub fn vae(mut self, path: impl Into<PathBuf>) -> Self {
        self.vae = Some(path.into());
        self
    }

    pub fn vae_format(mut self, format: VaeFormat) -> Self {
        self.vae_format = Some(format);
        self
    }

    /// The device to run on, by its ggml name, such as `CUDA0`.
    pub fn device(mut self, name: impl Into<String>) -> Self {
        self.device = Some(name.into());
        self
    }

    /// Memory-maps the weight files instead of reading them in.
    pub fn mmap(mut self, mmap: bool) -> Self {
        self.mmap = mmap;
        self
    }

    /// Runs the denoiser's linear layers in INT8: sd.cpp requantizes the
    /// weights it can, with one scale per output channel, on CUDA, HIP, MUSA,
    /// and Vulkan. Elsewhere, and for a layer it can't, they run as stored.
    pub fn int8(mut self, int8: bool) -> Self {
        self.int8 = int8;
        self
    }
}

/// One generation, set one by one as `OpenOptions` is. Whatever is left unset
/// keeps sd.cpp's own default.
#[derive(Clone, Debug)]
pub struct ImageParams {
    pub(crate) prompt: String,
    pub(crate) negative_prompt: String,
    pub(crate) size: Option<(u32, u32)>,
    pub(crate) init: Option<RgbImage>,
    pub(crate) mask: Option<GrayImage>,
    pub(crate) references: Vec<RgbImage>,
    pub(crate) cfg: Option<f32>,
    pub(crate) scheduler: Option<Scheduler>,
    pub(crate) flow_shift: Option<f32>,
    pub(crate) sample_method: Option<SampleMethod>,
    pub(crate) steps: Option<u32>,
    pub(crate) sigmas: Vec<f32>,
    pub(crate) loras: Vec<(PathBuf, f32)>,
    pub(crate) vae_tile: Option<u32>,
    pub(crate) strength: Option<f32>,
    pub(crate) seed: Option<i64>,
    pub(crate) count: Option<u32>,
}

impl ImageParams {
    /// Images of `prompt`.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: String::new(),
            size: None,
            init: None,
            mask: None,
            references: Vec::new(),
            cfg: None,
            scheduler: None,
            flow_shift: None,
            sample_method: None,
            steps: None,
            sigmas: Vec::new(),
            loras: Vec::new(),
            vae_tile: None,
            strength: None,
            seed: None,
            count: None,
        }
    }

    /// What to steer away from, with classifier-free guidance.
    pub fn negative_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.negative_prompt = prompt.into();
        self
    }

    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width, height));
        self
    }

    /// The image to start from, for inpainting.
    pub fn init(mut self, image: RgbImage) -> Self {
        self.init = Some(image);
        self
    }

    /// Where to paint: white is repainted.
    pub fn mask(mut self, mask: GrayImage) -> Self {
        self.mask = Some(mask);
        self
    }

    /// The images the model edits or draws from.
    pub fn references(mut self, images: Vec<RgbImage>) -> Self {
        self.references = images;
        self
    }

    /// Classifier-free guidance on the text.
    pub fn cfg(mut self, scale: f32) -> Self {
        self.cfg = Some(scale);
        self
    }

    pub fn scheduler(mut self, scheduler: Scheduler) -> Self {
        self.scheduler = Some(scheduler);
        self
    }

    /// The flow-matching time shift; unset keeps the model's own.
    pub fn flow_shift(mut self, shift: f32) -> Self {
        self.flow_shift = Some(shift);
        self
    }

    pub fn sample_method(mut self, method: SampleMethod) -> Self {
        self.sample_method = Some(method);
        self
    }

    pub fn steps(mut self, steps: u32) -> Self {
        self.steps = Some(steps);
        self
    }

    /// The noise levels to step through, ending in zero, in place of the
    /// scheduler's own.
    pub fn sigmas(mut self, sigmas: &[f32]) -> Self {
        self.sigmas = sigmas.to_vec();
        self
    }

    /// Adds the LoRA at `path` at `multiplier` strength. sd.cpp runs it beside
    /// quantized or offloaded weights and merges it into the rest.
    pub fn lora(mut self, path: impl Into<PathBuf>, multiplier: f32) -> Self {
        self.loras.push((path.into(), multiplier));
        self
    }

    /// Encodes and decodes in square tiles this many pixels a side, which
    /// takes less memory; unset runs the VAE whole.
    pub fn vae_tile(mut self, side: u32) -> Self {
        self.vae_tile = Some(side);
        self
    }

    /// How far from `init` to start: 1 repaints it from noise.
    pub fn strength(mut self, strength: f32) -> Self {
        self.strength = Some(strength);
        self
    }

    /// sd.cpp's seed; -1 picks one at random.
    pub fn seed(mut self, seed: i64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// How many images to generate.
    pub fn count(mut self, count: u32) -> Self {
        self.count = Some(count);
        self
    }
}
