import { randomUUID } from "node:crypto";
import { Router } from "express";
import multer from "multer";
import { z } from "zod";
import { AiServiceError, uploadDocument } from "../aiClient.js";
import { requireAuth } from "../auth.js";
import { config } from "../config.js";
import { one, query } from "../db.js";
import { saveFile } from "../storage.js";

const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: config.maxUploadMb * 1024 * 1024 } });
const nameSchema = z.string().trim().min(1).max(200);

export const documentsRouter = Router();
documentsRouter.use(requireAuth);

documentsRouter.get("/", async (req, res) => {
  const { rows } = await query(
    "SELECT id, document_name, size_bytes, pages, chunks, created_at FROM documents WHERE user_id = $1 ORDER BY created_at DESC",
    [req.user.id],
  );
  res.json({ documents: rows });
});

// Upload a pitch deck: store the original (S3/disk), then index it into Chroma via the AI service.
documentsRouter.post("/", upload.single("file"), async (req, res) => {
  const name = nameSchema.safeParse(req.body?.documentName);
  if (!req.file || !name.success) return res.status(400).json({ error: "file and documentName are required" });
  if (!req.file.buffer.subarray(0, 4).equals(Buffer.from("%PDF"))) return res.status(415).json({ error: "PDF only" });

  const key = `decks/${req.user.id}/${randomUUID()}.pdf`;
  const storageKey = await saveFile(key, req.file.buffer, "application/pdf");
  let indexed;
  try {
    indexed = await uploadDocument(req.file.buffer, req.file.originalname || "deck.pdf", name.data);
  } catch (err) {
    const status = err instanceof AiServiceError && err.status < 500 ? err.status : 502;
    return res.status(status).json({ error: `indexing failed: ${err.message}` });
  }
  const doc = await one(
    `INSERT INTO documents(user_id, document_name, storage_key, size_bytes, pages, chunks)
     VALUES ($1, $2, $3, $4, $5, $6) RETURNING id, document_name, size_bytes, pages, chunks, created_at`,
    [req.user.id, name.data, storageKey, req.file.size, indexed.pages ?? null, indexed.chunks ?? null],
  );
  res.status(201).json({ document: doc });
});
