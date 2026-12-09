// Central env config (Part 15: environment management). Fail fast on missing prod secrets.
const env = process.env;
const isProd = env.NODE_ENV === "production";

function required(name, devDefault) {
  const v = env[name];
  if (v) return v;
  if (isProd || devDefault === undefined) throw new Error(`Missing required env var ${name}`);
  return devDefault;
}

export const config = {
  isProd,
  port: Number(env.PORT || 4000),
  databaseUrl: required("DATABASE_URL", "postgresql://pitchprobe:pitchprobe@localhost:5432/pitchprobe"),
  redisUrl: required("REDIS_URL", "redis://localhost:6379"),
  aiServiceUrl: required("AI_SERVICE_URL", "http://localhost:8000"),
  aiServiceKey: env.AI_SERVICE_API_KEY || "",
  jwtSecret: required("JWT_SECRET", "dev-only-secret-change-me"),
  jwtExpiresIn: env.JWT_EXPIRES_IN || "7d",
  corsOrigins: (env.CORS_ORIGINS || "http://localhost:3000").split(",").map((s) => s.trim()),
  workerConcurrency: Number(env.WORKER_CONCURRENCY || 2),
  maxUploadMb: Number(env.MAX_UPLOAD_MB || 25),
  // File storage: S3 when S3_BUCKET is set, local disk otherwise (dev).
  s3: {
    bucket: env.S3_BUCKET || "",
    region: env.S3_REGION || env.AWS_REGION || "us-east-1",
    endpoint: env.S3_ENDPOINT || undefined, // e.g. Cloudflare R2 / MinIO
  },
  uploadDir: env.UPLOAD_DIR || "./uploads",
  reportCacheTtlSec: Number(env.REPORT_CACHE_TTL_SEC || 3600),
};
