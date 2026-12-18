//! Export: pages as PNG, JPEG, WebP, AVIF, JPEG XL, or PSD files in a folder,
//! and as a CBZ of those images or a PDF there, named by a filename pattern.
//! As images, the pages a long strip was cut into go out as that strip again.
//! The menu picks the folder in a dialog, and the agent's `export` tool is
//! told.

use std::{
    collections::HashSet,
    io::Write as _,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context as _, anyhow, ensure};
use fs_err::File;
use image::{
    ColorType, DynamicImage, Rgba, RgbaImage,
    codecs::{
        avif::AvifEncoder,
        jpeg::JpegEncoder,
        png::{CompressionType, FilterType, PngEncoder},
    },
    imageops,
};
use jxl_codec::{Channels, EncodeOptions, Quality, Samples};
use koharu_agent::{failed, schema};
use koharu_psd::Labels;
use koharu_renderer::Renderer;
use koharu_scene::{Background, Page, PageId, Session};
use krilla::{Document, geom::Size, image::Image, page::PageSettings};
use parking_lot::Mutex;
use rig_core::tool::{Tool, ToolContext, ToolExecutionError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use specta::Type;
use tauri::{State, Window, ipc::Channel};
use tauri_runtime_cef::CefRuntime;

use self::naming::{Names, Template};
use super::{Result, import::PDF_SCALE};
use crate::app::App;

mod naming;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Type, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    /// Each page as an image in the export's `ImageFormat`.
    Images,
    Psd,
    /// The pages' images in the export's `ImageFormat`, in one archive.
    Cbz,
    Pdf,
}

#[derive(Clone, Debug, Deserialize, Type, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportOptions {
    pub formats: Vec<ExportFormat>,
    /// How the page images and a CBZ's entries are written.
    pub image: ImageFormat,
    /// A file's name without its extension: `{index}`, `{index:04}`, and
    /// `{label}`, the page's name, between literal text.
    pub pattern: String,
    /// Image and PSD files each in a folder of their own.
    pub subfolders: bool,
}

/// How a flattened page is written: PNG's without loss, the others at a
/// quality from 1 to 100, where JPEG XL's 100 is lossless.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Type, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ImageFormat {
    Png,
    Jpeg {
        #[schemars(range(min = 1, max = 100))]
        quality: u8,
    },
    Webp {
        #[schemars(range(min = 1, max = 100))]
        quality: u8,
    },
    Avif {
        #[schemars(range(min = 1, max = 100))]
        quality: u8,
    },
    Jxl {
        #[schemars(range(min = 1, max = 100))]
        quality: u8,
    },
}

impl ImageFormat {
    fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg { .. } => "jpg",
            Self::Webp { .. } => "webp",
            Self::Avif { .. } => "avif",
            Self::Jxl { .. } => "jxl",
        }
    }

    /// Fails for an image larger than the format holds or than its readers
    /// open: JPEG's sides are 16 bits; libwebp's `WEBP_MAX_DIMENSION` is
    /// 16383; libavif opens 32768 pixels a side and 16384² in all by
    /// default, as browsers and viewers do; and JPEG XL's codestream level
    /// 5, which every decoder reads, holds 2¹⁸ a side and 2²⁸ in all.
    fn check(self, width: u32, height: u32) -> anyhow::Result<()> {
        let (name, largest, most) = match self {
            Self::Png => return Ok(()),
            Self::Jpeg { .. } => ("JPEG", 65_535, u64::MAX),
            Self::Webp { .. } => ("WebP", 16_383, u64::MAX),
            Self::Avif { .. } => ("AVIF", 32_768, 16_384 * 16_384),
            Self::Jxl { .. } => ("JPEG XL", 1 << 18, 1 << 28),
        };
        ensure!(
            width.max(height) <= largest,
            "a {name} image is at most {largest} pixels a side, and this one is {width}×{height}"
        );
        ensure!(
            u64::from(width) * u64::from(height) <= most,
            "a {name} image holds at most {most} pixels, and this one is {width}×{height}"
        );
        Ok(())
    }

    fn encode(self, image: RgbaImage) -> anyhow::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        match self {
            // The png crate's own default compression: image's, the fastest,
            // leaves a page in near-grays twice the size.
            Self::Png => {
                let encoder = PngEncoder::new_with_quality(
                    &mut bytes,
                    CompressionType::Default,
                    FilterType::Adaptive,
                );
                if image.pixels().all(|pixel| pixel[3] == u8::MAX) {
                    opaque(image).write_with_encoder(encoder)?
                } else {
                    image.write_with_encoder(encoder)?
                }
            }
            // A page with no transparency needs no white under it.
            Self::Jpeg { quality } if image.pixels().all(|pixel| pixel[3] == u8::MAX) => {
                opaque(image)
                    .write_with_encoder(JpegEncoder::new_with_quality(&mut bytes, quality))?
            }
            // JPEG has no transparency, so the page is drawn over white, as
            // Photoshop's JPEG export does. Overlay's rounding can leave that
            // white's alpha at 254.
            Self::Jpeg { quality } => {
                let mut white =
                    RgbaImage::from_pixel(image.width(), image.height(), Rgba([255; 4]));
                imageops::overlay(&mut white, &image, 0, 0);
                opaque(white)
                    .write_with_encoder(JpegEncoder::new_with_quality(&mut bytes, quality))?
            }
            // libwebp leaves out the alpha of a page with no transparency.
            Self::Webp { quality } => {
                let (width, height) = image.dimensions();
                bytes = webp::Encoder::from_rgba(image.as_raw(), width, height)
                    .encode_simple(false, quality.into())
                    .map_err(|error| anyhow!("libwebp failed with {error:?}"))?
                    .to_vec();
            }
            // rav1e's speed 4 of 1 (slowest, smallest) to 10, cavif's default.
            Self::Avif { quality } => {
                let encoder = AvifEncoder::new_with_speed_quality(&mut bytes, 4, quality);
                if image.pixels().all(|pixel| pixel[3] == u8::MAX) {
                    opaque(image).write_with_encoder(encoder)?
                } else {
                    image.write_with_encoder(encoder)?
                }
            }
            Self::Jxl { quality } => {
                let (width, height) = image.dimensions();
                let image = if image.pixels().all(|pixel| pixel[3] == u8::MAX) {
                    opaque(image)
                } else {
                    DynamicImage::ImageRgba8(image)
                };
                let channels = match image.color() {
                    ColorType::L8 => Channels::Gray,
                    ColorType::Rgb8 => Channels::Rgb,
                    _ => Channels::Rgba,
                };
                // 100 is lossless, as `cjxl -q 100` is; libjxl's distance 0
                // still goes through XYB.
                let quality = match quality {
                    100 => Quality::Lossless,
                    q => Quality::Distance(jxl_codec::distance_from_quality(f32::from(q))),
                };
                bytes = jxl_codec::encode(
                    &jxl_codec::Image::new(width, height, channels, Samples::U8(image.as_bytes())),
                    &EncodeOptions {
                        quality,
                        ..EncodeOptions::default()
                    },
                )?;
            }
        }
        Ok(bytes)
    }
}

/// An opaque `image`, its alpha dropped unread, in the fewest channels that
/// hold it exactly: gray when every pixel is a gray, RGB otherwise.
fn opaque(image: RgbaImage) -> DynamicImage {
    let gray = image.pixels().all(|Rgba([r, g, b, _])| r == g && g == b);
    let image = DynamicImage::ImageRgba8(image);
    if gray {
        DynamicImage::ImageLuma8(image.to_luma8())
    } else {
        DynamicImage::ImageRgb8(image.to_rgb8())
    }
}

/// How many of an export's pages are written.
#[derive(Clone, Copy, Debug, Serialize, Type)]
pub struct ExportProgress {
    pub completed: u32,
    pub total: u32,
}

/// The export writing, which `stop_export` stops after the page it's on.
static EXPORTING: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);

/// Picks a folder, or takes `destination`, the one the user agreed to export
/// into, and writes `pages` of the open project there, in project order;
/// `on_progress` hears each page written. `labels` names a PSD's layers the
/// scene names nothing, in the interface's language. The project is the one
/// open when this starts. A stopped export keeps the files it wrote and no
/// unfinished archive. A picked folder already holding files of a kind the
/// export writes is answered back unwritten, so the interface asks first.
#[tauri::command]
#[specta::specta]
pub async fn export(
    app: State<'_, Arc<App>>,
    window: Window<CefRuntime>,
    pages: Vec<PageId>,
    options: ExportOptions,
    labels: Labels,
    destination: Option<PathBuf>,
    on_progress: Channel<ExportProgress>,
) -> Result<Option<PathBuf>> {
    let (name, session) = {
        let project = app.project.lock();
        let project = project.as_ref().context("no project is open")?;
        (project.name.clone(), Arc::clone(&project.session))
    };
    let template = Template::parse(&options.pattern)?;
    if options.formats.is_empty() || pages.is_empty() {
        return Err(anyhow::anyhow!("an export needs a format and a page").into());
    }
    let folder = match destination {
        Some(folder) => folder,
        None => {
            let Some(folder) = rfd::AsyncFileDialog::new()
                .set_parent(&window)
                .pick_folder()
                .await
                .map(|picked| picked.path().to_owned())
            else {
                return Ok(None);
            };
            if holds_files(&folder, &name, &options)? {
                return Ok(Some(folder));
            }
            folder
        }
    };
    // What's being typed is exported too.
    app.screen.finish_typing(Arc::clone(&app)).await;
    let stop = start();
    let app = Arc::clone(&app);
    let going = Arc::clone(&stop);
    let written = tokio::task::spawn_blocking(move || {
        let progress = |progress| {
            let _ = on_progress.send(progress);
        };
        let job = Job {
            renderer: &app.renderer,
            session: &session,
            template: &template,
            options: &options,
            labels: Some(&labels),
            stop: &stop,
            on_progress: &progress,
        };
        job.write(&name, &pages, &folder)
    })
    .await;
    finish(&going);
    written??;
    Ok(None)
}

/// Whether `folder` already holds files of a kind the export writes where it
/// writes them: page images or PSDs, or the CBZ or PDF named after the
/// project. After upstream's check of the folder's files before an export
/// (koharu-rs/koharu a6eb9734), as Lightroom's export asks what to do with
/// existing files.
fn holds_files(folder: &Path, name: &str, options: &ExportOptions) -> anyhow::Result<bool> {
    let formats = &options.formats;
    let image_files = formats.contains(&ExportFormat::Images);
    let psd_files = formats.contains(&ExportFormat::Psd);
    let holds = |kind: &str| -> anyhow::Result<bool> {
        let directory = match options.subfolders && image_files && psd_files {
            true => folder.join(kind),
            false => folder.to_owned(),
        };
        if !directory.is_dir() {
            return Ok(false);
        }
        Ok(fs_err::read_dir(directory)?.flatten().any(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|its| its.eq_ignore_ascii_case(kind))
        }))
    };
    Ok((image_files && holds(options.image.extension())?)
        || (psd_files && holds("psd")?)
        || (formats.contains(&ExportFormat::Cbz) && project_file(folder, name, "cbz").exists())
        || (formats.contains(&ExportFormat::Pdf) && project_file(folder, name, "pdf").exists()))
}

/// The CBZ or PDF an export writes into `folder`, named after the project.
fn project_file(folder: &Path, name: &str, extension: &str) -> PathBuf {
    folder.join(match sanitize_filename::sanitize(name.trim()) {
        stem if stem.is_empty() => format!("project.{extension}"),
        stem => format!("{stem}.{extension}"),
    })
}

/// Stops the export writing after the page it's on.
#[tauri::command]
#[specta::specta]
pub fn stop_export() {
    if let Some(going) = EXPORTING.lock().take() {
        going.store(true, Ordering::Relaxed);
    }
}

/// Makes an export the one writing, and stops the one before after the page
/// it's on, so two never write the same file.
fn start() -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    if let Some(going) = EXPORTING.lock().replace(Arc::clone(&stop)) {
        going.store(true, Ordering::Relaxed);
    }
    stop
}

/// Ends the export `stop` belongs to, unless another took its place.
fn finish(stop: &Arc<AtomicBool>) {
    EXPORTING
        .lock()
        .take_if(|current| Arc::ptr_eq(current, stop));
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExportArgs {
    /// The folder on this machine the files go into, as an absolute path,
    /// made if it isn't there.
    destination: PathBuf,
    /// The pages to export, which go out in the project's order whatever
    /// theirs; every page when left out.
    pages: Option<Vec<PageId>>,
    /// What the pages go out as and how their files are named.
    options: ExportOptions,
    /// The CBZ's and PDF's file name without its extension; `project` when
    /// left out.
    name: Option<String>,
    /// The names of the layers a PSD needs where the scene has none, in the
    /// user's language; needed for PSD files alone.
    labels: Option<Labels>,
}

/// The agent's `export`: the menu's, into the folder it's told.
pub(crate) struct Export;

impl Tool for Export {
    const NAME: &'static str = "export";
    type Args = ExportArgs;
    type Output = Vec<String>;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Write the project's pages, or some of them, into a folder on this machine as the \
         editor's export does: PNG, JPEG, WebP, AVIF, JPEG XL, or layered PSD files named by a \
         pattern, and a CBZ of the images or a PDF. Replaces the files already there, and stops \
         an export already writing. Answers the files written, relative to the folder."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        schema::<ExportArgs>()
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        args: ExportArgs,
    ) -> std::result::Result<Vec<String>, Self::Error> {
        let tools = koharu_agent::project(context)?;
        let ExportArgs {
            destination,
            pages,
            options,
            name,
            labels,
        } = args;
        if !destination.is_absolute() {
            return Err(failed("the destination isn't an absolute path"));
        }
        if options.formats.is_empty() {
            return Err(failed("an export needs a format"));
        }
        let template = Template::parse(&options.pattern).map_err(failed)?;
        let pages = match pages {
            Some(pages) => pages,
            None => tools
                .session()
                .lock()
                .project()
                .pages()
                .map(|page| page.id)
                .collect(),
        };
        if pages.is_empty() {
            return Err(failed("there are no pages to export"));
        }
        let stop = start();
        let going = Arc::clone(&stop);
        // On a blocking thread, an export already writing finishes even when
        // the call is dropped.
        let written = tokio::task::spawn_blocking(move || {
            let job = Job {
                renderer: tools.renderer(),
                session: tools.session(),
                template: &template,
                options: &options,
                labels: labels.as_ref(),
                stop: &stop,
                on_progress: &|_: ExportProgress| {},
            };
            job.write(&name.unwrap_or_default(), &pages, &destination)
                .map_err(|error| failed(format!("{error:#}")))
        })
        .await;
        finish(&going);
        written.map_err(failed)?
    }
}

struct Job<'a> {
    renderer: &'a Renderer,
    session: &'a Mutex<Session>,
    template: &'a Template,
    options: &'a ExportOptions,
    /// Needed when PSD files are written.
    labels: Option<&'a Labels>,
    stop: &'a AtomicBool,
    on_progress: &'a dyn Fn(ExportProgress),
}

impl Job<'_> {
    /// Answers the files written, relative to `folder`; a stopped export the
    /// ones written before it stopped.
    fn write(&self, name: &str, pages: &[PageId], folder: &Path) -> anyhow::Result<Vec<String>> {
        let chosen: HashSet<PageId> = pages.iter().copied().collect();
        let runs = {
            let session = self.session.lock();
            let project = session.project();
            for &page in &chosen {
                project.page(page)?;
            }
            runs(
                project
                    .pages()
                    .enumerate()
                    .filter(|(_, page)| chosen.contains(&page.id)),
            )
        };
        let formats = &self.options.formats;
        let image_format = self.options.image;
        let extension = image_format.extension();
        let image_files = formats.contains(&ExportFormat::Images);
        let psd_files = formats.contains(&ExportFormat::Psd);
        let labels = match (psd_files, self.labels) {
            (true, None) => anyhow::bail!("a PSD export needs its layers' labels"),
            (_, labels) => labels,
        };
        fs_err::create_dir_all(folder)?;
        let directory = |extension: &str| -> anyhow::Result<PathBuf> {
            let directory = match self.options.subfolders && image_files && psd_files {
                true => folder.join(extension),
                false => folder.to_owned(),
            };
            fs_err::create_dir_all(&directory)?;
            Ok(directory)
        };
        let images_out = image_files || formats.contains(&ExportFormat::Cbz);
        // Fails before anything is written when an image is larger than its
        // format holds.
        if images_out {
            for run in &runs {
                image_format.check(run.width, run.height)?;
            }
        }
        let image_folder = image_files.then(|| directory(extension)).transpose()?;
        let psd_folder = psd_files.then(|| directory("psd")).transpose()?;
        let archive_path = formats
            .contains(&ExportFormat::Cbz)
            .then(|| project_file(folder, name, "cbz"));
        let mut archive = archive_path
            .as_ref()
            .map(|path| anyhow::Ok(::zip::ZipWriter::new(File::create(path)?)))
            .transpose()?;
        let pdf_path = formats
            .contains(&ExportFormat::Pdf)
            .then(|| project_file(folder, name, "pdf"));
        let mut pdf_document = pdf_path.is_some().then(Document::new);
        let total = u32::try_from(runs.iter().map(|run| run.pages.len()).sum::<usize>())
            .unwrap_or(u32::MAX);
        // A strip is a webtoon's, which reads down, not right to left.
        let strips = runs.iter().any(|run| run.pages.len() > 1);
        let mut entries = 0usize;
        let mut completed = 0u32;
        (self.on_progress)(ExportProgress { completed, total });
        let renderer = self.renderer.passing();
        // Names repeat across folders and the archive, but never within one.
        let (mut image_names, mut psd_names, mut entry_names) =
            (Names::default(), Names::default(), Names::default());
        let mut written = Vec::new();
        let relative = |path: &Path| {
            let path = path.strip_prefix(folder).unwrap_or(path);
            path.to_string_lossy().into_owned()
        };
        for run in runs {
            if self.stop.load(Ordering::Relaxed) {
                drop(archive);
                if let Some(path) = archive_path {
                    fs_err::remove_file(path)?;
                }
                return Ok(written);
            }
            if images_out || pdf_document.is_some() {
                let images = run
                    .pages
                    .iter()
                    .map(|(_, page, _)| -> anyhow::Result<RgbaImage> {
                        let frame = renderer.render(&self.session.lock(), *page)?;
                        Ok(frame.rasterize()?.image)
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                if images_out {
                    // A run takes its first page's name.
                    let (index, _, label) = &run.pages[0];
                    let stem = self.template.render(*index, label)?;
                    let joined = match &images[..] {
                        [image] => image.clone(),
                        _ => {
                            let mut strip = RgbaImage::new(run.width, run.height);
                            let mut top = 0;
                            for image in &images {
                                imageops::replace(&mut strip, image, 0, top);
                                top += i64::from(image.height());
                            }
                            strip
                        }
                    };
                    let encoded = image_format.encode(joined)?;
                    if let Some(directory) = &image_folder {
                        let file = format!("{}.{extension}", image_names.unique(stem.clone()));
                        let path = directory.join(file);
                        fs_err::write(&path, &encoded)?;
                        written.push(relative(&path));
                    }
                    if let Some(archive) = &mut archive {
                        // Already-compressed images gain nothing from deflate.
                        let options = ::zip::write::SimpleFileOptions::default()
                            .compression_method(::zip::CompressionMethod::Stored);
                        archive.start_file(
                            format!("{}.{extension}", entry_names.unique(stem)),
                            options,
                        )?;
                        archive.write_all(&encoded)?;
                        entries += 1;
                    }
                }
                if let Some(pdf) = &mut pdf_document {
                    for image in images {
                        let (width, height) = image.dimensions();
                        // Import's own scale, so a page read back keeps its pixels.
                        let size =
                            Size::from_wh(width as f32 / PDF_SCALE, height as f32 / PDF_SCALE)
                                .context("a page has no pixels")?;
                        pdf.start_page_with(PageSettings::new(size))
                            .surface()
                            .draw_image(Image::from_rgba8(image.into_raw(), width, height), size);
                    }
                }
            }
            if let (Some(directory), Some(labels)) = (&psd_folder, labels) {
                for (index, page, label) in &run.pages {
                    let stem = self.template.render(*index, label)?;
                    let psd =
                        koharu_psd::export(&self.session.lock(), self.renderer, *page, labels)?;
                    let path = directory.join(format!("{}.psd", psd_names.unique(stem)));
                    fs_err::write(&path, psd)?;
                    written.push(relative(&path));
                }
            }
            completed =
                completed.saturating_add(u32::try_from(run.pages.len()).unwrap_or(u32::MAX));
            (self.on_progress)(ExportProgress { completed, total });
        }
        if let (Some(mut archive), Some(path)) = (archive, &archive_path) {
            archive.start_file("ComicInfo.xml", ::zip::write::SimpleFileOptions::default())?;
            archive.write_all(comic_info(name.trim(), entries, strips).as_bytes())?;
            archive.finish()?;
            written.push(relative(path));
        }
        if let (Some(path), Some(pdf)) = (pdf_path, pdf_document) {
            fs_err::write(&path, pdf.finish()?)?;
            written.push(relative(&path));
        }
        Ok(written)
    }
}

/// The ComicInfo.xml a CBZ carries, the Anansi Project's schema v2.0, which
/// readers such as Komga and Kavita read: the project's name as its series,
/// its page count, and manga's right-to-left reading unless it holds a
/// webtoon's strip. After koharu-context's `comic_info` by ofekn1
/// (https://github.com/ofekn1/koharu-context, `crates/cfmt/src/export.rs`).
fn comic_info(name: &str, pages: usize, strips: bool) -> String {
    let escape = |text: &str| {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    };
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<ComicInfo \
         xmlns:xsd=\"http://www.w3.org/2001/XMLSchema\" \
         xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n",
    );
    if !name.is_empty() {
        xml.push_str(&format!("  <Series>{}</Series>\n", escape(name)));
    }
    xml.push_str(&format!("  <PageCount>{pages}</PageCount>\n"));
    if !strips {
        xml.push_str("  <Manga>YesAndRightToLeft</Manga>\n");
    }
    xml.push_str("</ComicInfo>\n");
    xml
}

/// Pages that go out as one image: a page, or a run of the pages a long strip
/// was cut into, each showing the part of it right under the last's, joined
/// as Clip Studio Paint's Export webtoon writes a long canvas whole. It takes
/// its first page's name, so exporting it again replaces its own file.
struct Run {
    /// Each page's 1-based place in the project, id, and name.
    pages: Vec<(usize, PageId, String)>,
    width: u32,
    height: u32,
}

/// `pages`, each with its 0-based place in the project, as the images they go
/// out as.
fn runs<'a>(pages: impl IntoIterator<Item = (usize, &'a Page)>) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    let mut last = None;
    for (index, page) in pages {
        let entry = (index + 1, page.id, page.name.clone().unwrap_or_default());
        match runs.last_mut() {
            Some(run) if continues(last, page.background) => {
                run.pages.push(entry);
                run.height += page.size.height;
            }
            _ => runs.push(Run {
                pages: vec![entry],
                width: page.size.width,
                height: page.size.height,
            }),
        }
        last = page.background;
    }
    runs
}

/// Whether a page with background `next` shows the part of a strip right
/// under one with `previous`.
fn continues(previous: Option<Background>, next: Option<Background>) -> bool {
    let (Some(previous), Some(next)) = (previous, next) else {
        return false;
    };
    let (Some(above), Some(below)) = (previous.region, next.region) else {
        return false;
    };
    previous.file == next.file
        && above.x == below.x
        && above.width == below.width
        && i64::from(above.y) + i64::from(above.height) == i64::from(below.y)
}
