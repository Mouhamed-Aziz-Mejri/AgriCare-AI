import { ApiError } from "./api.js";

/** Decode the picked file, fix EXIF rotation, shrink to maxSide and re-encode as JPEG.
 *  Phone photos are often 4000px+; this keeps uploads fast on mobile data. */
export async function resizeToBlob(file, maxSide = 1280, quality = 0.9) {
  if (file.type && !file.type.startsWith("image/")) throw new ApiError("badFile");
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw new ApiError("badFile");
  }
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close?.();
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new ApiError("badFile"))), "image/jpeg", quality)
  );
}

/** Small square JPEG data-URL used for the "recent scans" list. */
export async function makeThumbnail(blob, size = 96) {
  try {
    const bmp = await createImageBitmap(blob);
    const side = Math.min(bmp.width, bmp.height);
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    canvas.getContext("2d").drawImage(bmp, (bmp.width - side) / 2, (bmp.height - side) / 2, side, side, 0, 0, size, size);
    bmp.close?.();
    return canvas.toDataURL("image/jpeg", 0.6);
  } catch {
    return null;
  }
}
