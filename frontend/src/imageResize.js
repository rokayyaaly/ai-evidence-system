// Shrinks a photo that is over the upload limit, in the browser.
// The original is hashed first, and for JPEGs the EXIF/XMP metadata is copied into the
// smaller copy so the metadata checks (editing software, dates, AI markers) still work.
import { sha256Hex } from "./audioConvert";

const RESIZABLE = /^image\/(jpeg|png|webp)$/;

export function canResizeInBrowser(file) {
  return RESIZABLE.test(file.type || "") || /\.(jpe?g|png|webp)$/i.test(file.name || "");
}

// APP1 segments (EXIF and XMP) of a JPEG, as raw bytes including their markers.
export function jpegMetadataSegments(bytes) {
  const segments = [];
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return segments;
  let i = 2;
  while (i + 4 <= bytes.length && bytes[i] === 0xff) {
    const marker = bytes[i + 1];
    if (marker === 0xda || marker === 0xd9) break; // start of scan / end of image
    const len = (bytes[i + 2] << 8) | bytes[i + 3];
    if (len < 2 || i + 2 + len > bytes.length) break;
    if (marker === 0xe1) segments.push(bytes.slice(i, i + 2 + len));
    i += 2 + len;
  }
  return segments;
}

// Insert segments right after the SOI marker of a JPEG.
export function insertJpegSegments(jpeg, segments) {
  if (!segments.length) return jpeg;
  const extra = segments.reduce((n, s) => n + s.length, 0);
  const out = new Uint8Array(jpeg.length + extra);
  out.set(jpeg.subarray(0, 2), 0);
  let o = 2;
  for (const s of segments) {
    out.set(s, o);
    o += s.length;
  }
  out.set(jpeg.subarray(2), o);
  return out;
}

function encode(canvas, quality) {
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Could not encode the image."))), "image/jpeg", quality)
  );
}

export async function resizeToFit(file, maxBytes, { quality = 0.92 } = {}) {
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const sha256 = await sha256Hex(buffer);
  const meta = file.type === "image/jpeg" || /\.jpe?g$/i.test(file.name) ? jpegMetadataSegments(bytes) : [];
  const metaBytes = meta.reduce((n, s) => n + s.length, 0);

  // Keep the pixels in stored orientation so they still match the copied EXIF orientation tag.
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "none" });
  } catch {
    bitmap = await createImageBitmap(file);
  }
  const { width, height } = bitmap;
  const target = maxBytes * 0.95 - metaBytes;
  let scale = Math.min(1, Math.sqrt(target / file.size) * 1.15);
  let blob;
  let w;
  let h;
  for (let attempt = 0; attempt < 10; attempt += 1) {
    w = Math.max(1, Math.round(width * scale));
    h = Math.max(1, Math.round(height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bitmap, 0, 0, w, h);
    blob = await encode(canvas, quality);
    if (blob.size <= target) break;
    scale *= Math.max(0.6, Math.sqrt(target / blob.size) * 0.97);
  }
  bitmap.close?.();
  if (blob.size > target) throw new Error("This photo could not be made small enough to upload.");

  const jpeg = insertJpegSegments(new Uint8Array(await blob.arrayBuffer()), meta);
  const name = file.name.replace(/\.[^.]+$/, "") + "-resized.jpg";
  return {
    file: new File([jpeg], name, { type: "image/jpeg" }),
    original: { name: file.name, size: file.size, sha256 },
    conversion:
      `Resized in the browser from ${width}×${height} to ${w}×${h} (JPEG ${Math.round(quality * 100)}%) ` +
      `to fit the upload limit${meta.length ? "; EXIF/XMP metadata copied" : "; metadata not kept"}. ` +
      "Resizing weakens pixel-level checks (error level, noise, AI detector)",
  };
}
