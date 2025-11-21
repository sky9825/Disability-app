import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import multer from "multer";
import vision from "@google-cloud/vision";
import speech from "@google-cloud/speech";
import { GoogleGenerativeAI } from "@google/generative-ai";
import OpenAI from "openai";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json({ limit: "10mb" }));

// ---------- Upload Handler ----------
const upload = multer({ storage: multer.memoryStorage() });

// ---------- Google Vision Setup ----------
const visionClient = new vision.ImageAnnotatorClient({
  keyFilename: process.env.GOOGLE_APPLICATION_CREDENTIALS, // ✅ This points to your JSON
});

// ---------- Google Speech-to-Text ----------
const speechClient = new speech.SpeechClient({
  keyFilename: process.env.GOOGLE_APPLICATION_CREDENTIALS,
});

// ---------- Gemini Setup ----------
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// ---------- OpenAI Setup ----------
const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

// ---------- ROOT ----------
app.get("/", (req, res) => {
  res.send("✅ VisionMate API is running successfully!");
});

// ---------- TEXT OCR ----------
app.post("/api/text-ocr", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No image uploaded" });

    const [result] = await visionClient.documentTextDetection(req.file.buffer);
    const text = result.fullTextAnnotation?.text || "";

    return res.json({ success: true, text });
  } catch (err) {
    console.error("OCR Error:", err);
    res.status(500).json({ error: "Text OCR failed" });
  }
});

// ---------- OBJECT DETECTION ----------
app.post("/api/detect-objects", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No image uploaded" });

    const [result] = await visionClient.objectLocalization({ image: { content: req.file.buffer } });

    const objects = result.localizedObjectAnnotations?.map(obj => ({
      name: obj.name,
      score: obj.score,
    })) || [];

    res.json({ success: true, objects });
  } catch (err) {
    console.error("Object Detection Error:", err);
    res.status(500).json({ error: "Object detection failed" });
  }
});

// ---------- FACE DETECTION ----------
app.post("/api/detect-faces", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "No image uploaded" });

    const [result] = await visionClient.faceDetection({ image: { content: req.file.buffer } });

    const faces = result.faceAnnotations?.length || 0;

    res.json({ success: true, faces });
  } catch (err) {
    console.error("Face Detection Error:", err);
    res.status(500).json({ error: "Face detection failed" });
  }
});

// ---------- TEXT SUMMARIZER ----------
app.post("/api/summarize", async (req, res) => {
  try {
    const { text } = req.body;

    if (!text || text.length < 10)
      return res.json({ summary: "Not enough text to summarize." });

    const model = genAI.getGenerativeModel({ model: "gemini-1.5-flash" });
    const result = await model.generateContent(`Summarize simply:\n${text}`);
    res.json({ success: true, summary: result.response.text().trim() });
  } catch (error) {
    console.error("Summary Error:", error);
    res.status(500).json({ error: "Failed to summarize text." });
  }
});

// ---------- SPEECH TRANSCRIPTION ----------
app.post("/api/transcribe", upload.single("audio"), async (req, res) => {
  try {
    const audioBytes = req.file.buffer.toString("base64");

    const request = {
      audio: { content: audioBytes },
      config: {
        encoding: "LINEAR16",
        sampleRateHertz: 16000,
        languageCode: "en-US",
      },
    };

    const [response] = await speechClient.recognize(request);
    const transcription = response.results.map(r => r.alternatives[0].transcript).join("\n");

    res.json({ success: true, transcription });
  } catch (err) {
    console.error("Transcription Error:", err);
    res.status(500).json({ error: "Transcription failed" });
  }
});

// ---------- GPT ASSISTANT CHAT ----------
app.post("/api/chat", async (req, res) => {
  try {
    const { message } = req.body;

    const completion = await openai.chat.completions.create({
      model: "gpt-4o-mini",
      messages: [
        { role: "system", content: "You are VisionMate, a friendly assistant." },
        { role: "user", content: message },
      ],
    });

    const reply = completion.choices[0].message.content;
    res.json({ success: true, reply });
  } catch (error) {
    console.error("GPT Error:", error);
    res.status(500).json({ error: "AI assistant failed" });
  }
});

// ---------- START SERVER ----------
const PORT = process.env.PORT || 4000;
app.listen(PORT, () =>
  console.log(`✅ VisionMate server running on http://localhost:${PORT}`)
);
