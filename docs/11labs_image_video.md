You're looking for **ElevenLabs Image Generation and Video Generation API documentation**.

ElevenLabs now exposes both through its **ElevenCreative Flows API**.

## **1. Image generation API**

Official documentation

REST API

- [Create Image Generation API](https://elevenlabs.io/docs/api-reference/flows/image/create?utm_source=chatgpt.com)
- [Get Image Generation API](https://elevenlabs.io/docs/api-reference/flows/image/get?utm_source=chatgpt.com)
- [Image & Video overview](https://elevenlabs.io/docs/eleven-creative/playground/image-video?gspk=YWQ3MjBiNWJmYmIx&gsxid=d8PEDVO9DsOGxj&ps_partner_key=YWQ3MjBiNWJmYmIx&ps_xid=d8PEDVO9DsOGxj&pscd=try.elevenlabs.io&utm_source=chatgpt.com)

**Endpoint:**

```
POST https://api.elevenlabs.io/v1/flows/image
```

Example:

```
{
  "model_id": "gemini-3-pro-image",
  "prompt": "A cinematic futuristic city at night",
  "aspect_ratio": "16:9",
  "resolution": "2K"
}
```

## **2. Video generation API**

Official documentation

REST API

- [Create Video Generation API](https://elevenlabs.io/docs/api-reference/flows/video/create?utm_source=chatgpt.com)
- [Image & Video API Quickstart](https://elevenlabs.io/docs/eleven-api/guides/cookbooks/image-and-video?utm_source=chatgpt.com)

**Endpoint:**

```
POST https://api.elevenlabs.io/v1/flows/video
```

Example:

```
{
  "model_id": "veo-3.1-fast-generate-001",
  "prompt": "A cinematic drone shot of Bangalore at sunset",
  "duration_secs": 8,
  "aspect_ratio": "16:9",
  "resolution": "1080p",
  "generate_audio": true
}
```

## **3. Available models**


| Image generation       | Video generation |
| ---------------------- | ---------------- |
| GPT Image 2            | Google Veo 3.1   |
| Gemini 3 Pro Image     | Veo 3.1 Fast     |
| Gemini 3.1 Flash Image | Seedance 2.0     |
| Seedream 5.0 Pro       | Seedance 2.5     |
| GPT Image 2.5          | Creatify Aurora  |


Model availability and access restrictions vary.

## **4. Important: How the API works**

Both APIs use asynchronous generation.

**Your application / backend**

**POST /v1/flows/image or /video**

**Generation ID + pending status**

**Webhook**

Recommended

**Polling**

Fallback

**Completed → Signed content URL → Download media**

A few important details:

- Image polling: no more than once every 2 seconds.
- Video polling: no more than once every 10 seconds.
- Webhooks are recommended for production.
- The documented Image & Video API quickstart requires a Pro plan or above.
- Failed generations are not charged.

Source:

ElevenLabs Documentation+1



**My recommendation:** Start with the Image & Video Quickstart. It contains Python and TypeScript SDK examples, model-specific request structures, webhook handling, polling, and result retrieval.