import bcrypt from "bcryptjs";
import { Router } from "express";
import jwt from "jsonwebtoken";
import { z } from "zod";
import { config } from "./config.js";
import { one } from "./db.js";

export const signToken = (user) =>
  jwt.sign({ sub: user.id, email: user.email }, config.jwtSecret, { expiresIn: config.jwtExpiresIn });

export function verifyToken(token) {
  const payload = jwt.verify(token, config.jwtSecret);
  return { id: payload.sub, email: payload.email };
}

export function requireAuth(req, res, next) {
  const header = req.headers.authorization || "";
  const token = header.startsWith("Bearer ") ? header.slice(7) : null;
  if (!token) return res.status(401).json({ error: "missing token" });
  try {
    req.user = verifyToken(token);
    next();
  } catch {
    res.status(401).json({ error: "invalid token" });
  }
}

const credentials = z.object({
  email: z.email().transform((e) => e.toLowerCase()),
  password: z.string().min(8).max(200),
  name: z.string().max(100).optional(),
});

export const authRouter = Router();

authRouter.post("/register", async (req, res) => {
  const parsed = credentials.safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: "invalid input", issues: parsed.error.issues });
  const { email, password, name } = parsed.data;
  if (await one("SELECT 1 FROM users WHERE email = $1", [email])) {
    return res.status(409).json({ error: "email already registered" });
  }
  const user = await one(
    "INSERT INTO users(email, name, password_hash) VALUES ($1, $2, $3) RETURNING id, email, name",
    [email, name ?? null, await bcrypt.hash(password, 10)],
  );
  res.status(201).json({ token: signToken(user), user });
});

authRouter.post("/login", async (req, res) => {
  const parsed = credentials.omit({ name: true }).safeParse(req.body);
  if (!parsed.success) return res.status(400).json({ error: "invalid input" });
  const user = await one("SELECT id, email, name, password_hash FROM users WHERE email = $1", [parsed.data.email]);
  if (!user || !(await bcrypt.compare(parsed.data.password, user.password_hash))) {
    return res.status(401).json({ error: "wrong email or password" });
  }
  res.json({ token: signToken(user), user: { id: user.id, email: user.email, name: user.name } });
});

authRouter.get("/me", requireAuth, async (req, res) => {
  res.json({ user: await one("SELECT id, email, name FROM users WHERE id = $1", [req.user.id]) });
});
