import { canResizeInBrowser, insertJpegSegments, jpegMetadataSegments } from "./imageResize";

const seg = (marker, payload) => [0xff, marker, (payload.length + 2) >> 8, (payload.length + 2) & 255, ...payload];

const jpeg = Uint8Array.from([
  0xff, 0xd8,
  ...seg(0xe0, [0x4a, 0x46, 0x49, 0x46, 0]),        // APP0 JFIF
  ...seg(0xe1, [0x45, 0x78, 0x69, 0x66, 0, 0, 1, 2]), // APP1 Exif
  ...seg(0xe1, [0x68, 0x74, 0x74, 0x70]),           // APP1 XMP
  ...seg(0xdb, [0, 1, 2]),                          // DQT
  0xff, 0xda, 0, 2, 9, 9, 9,                         // SOS + data
  0xff, 0xd9,
]);

test("extracts EXIF and XMP segments", () => {
  const segs = jpegMetadataSegments(jpeg);
  expect(segs).toHaveLength(2);
  expect(Array.from(segs[0].slice(0, 2))).toEqual([0xff, 0xe1]);
  expect(Array.from(segs[0].slice(4, 8))).toEqual([0x45, 0x78, 0x69, 0x66]);
});

test("inserts segments after SOI and keeps the rest intact", () => {
  const target = Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0, 2, 0xff, 0xd9]);
  const segs = jpegMetadataSegments(jpeg);
  const out = insertJpegSegments(target, segs);
  expect(out.length).toBe(target.length + segs[0].length + segs[1].length);
  expect(Array.from(out.slice(0, 4))).toEqual([0xff, 0xd8, 0xff, 0xe1]);
  expect(Array.from(out.slice(-6))).toEqual([0xff, 0xe0, 0, 2, 0xff, 0xd9]);
  expect(jpegMetadataSegments(out)).toHaveLength(2);
});

test("ignores non-JPEG data and knows what it can resize", () => {
  expect(jpegMetadataSegments(Uint8Array.from([0x89, 0x50, 0x4e, 0x47]))).toEqual([]);
  expect(canResizeInBrowser(new File([], "a.JPG"))).toBe(true);
  expect(canResizeInBrowser(new File([], "x", { type: "image/webp" }))).toBe(true);
  expect(canResizeInBrowser(new File([], "clip.mp4", { type: "video/mp4" }))).toBe(false);
});
