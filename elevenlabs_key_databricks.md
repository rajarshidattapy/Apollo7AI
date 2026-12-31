All three services are deployed and running in your Databricks workspace, but **images and video can't be generated yet because you have no ElevenLabs key**. I stored a placeholder in its place.

| Service | URL | What I tested |

|---|---|---|

| Character | [https://orpheus-character-dev-7474657240663242.aws.databricksapps.com](https://orpheus-character-dev-7474657240663242.aws.databricksapps.com) | A test job ran all the way to ElevenLabs, which rejected the placeholder key |

| Video | [https://orpheus-video-dev-7474657240663242.aws.databricksapps.com](https://orpheus-video-dev-7474657240663242.aws.databricksapps.com) | Health check and database tables only; I haven't run a video job |

| Audio | [https://orpheus-audio-dev-7474657240663242.aws.databricksapps.com](https://orpheus-audio-dev-7474657240663242.aws.databricksapps.com) | Made a real one-second MP3 using Sarvam |

**What I changed**

\- **Your own workspace:** the project files pointed to a different Databricks workspace, so I switched the `dev` setup to yours. The old apps there are untouched.

\- **Audio:** it couldn't have run on Databricks as written, so I fixed its `ffmpeg`, file storage and login handling.

\- **Video:** it now uses Sarvam as its LLM, matching your `.env`.

\- **In Databricks:** I created a catalog, three service identities and the secrets, copied from your `.env` files.

**To finish the setup**

1\. **Add your ElevenLabs key.** Run each command and paste the key when asked:

   \`\`\`

   databricks secrets put-secret orpheus_character_secrets elevenlabs_api_key

   databricks secrets put-secret orpheus_audio_secrets elevenlabs_api_key

   \`\`\`

   The video service uses the character one. Then restart all three apps.

2\. **Connect the backend.** It still has the old URLs and empty tokens. Databricks tokens expire after about an hour and the backend can't renew them, so pasting one in only works briefly. It needs a small code change to fetch its own, using the `orpheus-backend` identity I created.

3\. **Scene approval.** In this mode video jobs wait for you to approve each scene, and the production page has no button for that yet.

If your workspace is on the Free Edition, the apps also stop after about 24 hours and need starting again. On a paid plan they cost money while running.

The changes aren't committed yet. Should I do the backend connection and the approve button next, then commit it all to your fork?