// File storage (Part 14: S3 for files). S3/R2/MinIO when S3_BUCKET is set, local disk otherwise.
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { PutObjectCommand, S3Client } from "@aws-sdk/client-s3";
import { config } from "./config.js";

let s3;

export async function saveFile(key, buffer, contentType) {
  if (config.s3.bucket) {
    s3 ??= new S3Client({ region: config.s3.region, endpoint: config.s3.endpoint, forcePathStyle: !!config.s3.endpoint });
    await s3.send(new PutObjectCommand({ Bucket: config.s3.bucket, Key: key, Body: buffer, ContentType: contentType }));
    return `s3://${config.s3.bucket}/${key}`;
  }
  const full = path.resolve(config.uploadDir, key);
  await mkdir(path.dirname(full), { recursive: true });
  await writeFile(full, buffer);
  return full;
}
