from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled
from google import genai
from notion_client import Client as NotionClient
import re
import json
import os
import logging
from collections import deque
from pathlib import Path
from dotenv import load_dotenv
import httpx

load_dotenv(override=True)

# ─── In-memory log buffer ─────────────────────────────────────────────────────
log_buffer: deque[str] = deque(maxlen=200)

class _BufHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        log_buffer.append(self.format(record))

_handler = _BufHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
logging.getLogger().addHandler(_handler)
logging.getLogger().setLevel(logging.DEBUG)
log = logging.getLogger("yt_notion")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
NOTION_API_KEY = os.getenv("NOTION_API_KEY")
NOTION_DATABASE_ID = os.getenv("NOTION_DATABASE_ID")

gemini = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
notion = NotionClient(auth=NOTION_API_KEY) if NOTION_API_KEY else None

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

app = FastAPI(title="YT-Notion Sync Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    youtube_url: str


# ─── Helpers ──────────────────────────────────────────────────────────────────

def extract_video_id(url: str) -> str | None:
    for pat in [
        r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]{11})",
        r"embed/([a-zA-Z0-9_-]{11})",
    ]:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def get_video_title(video_id: str) -> str:
    log.info(f"영상 제목 가져오는 중: {video_id}")
    try:
        r = httpx.get(
            f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
            timeout=10,
            follow_redirects=True,
        )
        if r.status_code == 200:
            title = r.json().get("title", f"Video {video_id}")
            log.info(f"제목: {title}")
            return title
    except Exception as e:
        log.warning(f"제목 가져오기 실패: {e}")
    return f"YouTube Video {video_id}"


def get_transcript(video_id: str) -> tuple[str, str]:
    log.info("자막 추출 시작")
    api = YouTubeTranscriptApi()
    try:
        for lang in (["ko"], ["en"]):
            try:
                data = api.fetch(video_id, languages=lang)
                text = " ".join(s.text for s in data)
                log.info(f"자막 추출 성공 ({lang[0]}, {len(text)}자)")
                return text, lang[0]
            except Exception as e:
                log.debug(f"언어 {lang[0]} 실패: {e}")
                continue
        data = api.fetch(video_id)
        text = " ".join(s.text for s in data)
        log.info(f"자막 추출 성공 (unknown, {len(text)}자)")
        return text, "unknown"
    except TranscriptsDisabled:
        log.error("자막 비활성화된 영상")
        raise HTTPException(400, "이 영상은 자막이 비활성화되어 있습니다.")
    except NoTranscriptFound:
        log.error("자막 없음")
        raise HTTPException(400, "이 영상에 자막이 없습니다.")
    except Exception as e:
        log.error(f"자막 추출 실패: {e}")
        raise HTTPException(400, f"자막 추출 실패: {e}")


def chunk_text(text: str, max_chars: int = 50_000) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks, cur, cur_len = [], [], 0
    for sent in text.split(". "):
        n = len(sent) + 2
        if cur_len + n > max_chars and cur:
            chunks.append(". ".join(cur) + ".")
            cur, cur_len = [sent], n
        else:
            cur.append(sent)
            cur_len += n
    if cur:
        chunks.append(". ".join(cur))
    return chunks


def gemini_generate(prompt: str) -> str:
    resp = gemini.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return resp.text or ""


def summarize(transcript: str, language: str, title: str) -> dict:
    if not gemini:
        raise HTTPException(500, "GEMINI_API_KEY가 설정되지 않았습니다.")

    log.info(f"Gemini 분석 시작 (자막 {len(transcript)}자)")
    chunks = chunk_text(transcript)
    if len(chunks) > 1:
        parts = []
        for i, chunk in enumerate(chunks):
            text = gemini_generate(
                f"다음은 긴 영상 자막의 파트 {i+1}/{len(chunks)}입니다. 핵심 내용을 2-3문단으로 요약하세요:\n\n{chunk}"
            )
            parts.append(text)
        analysis_input = "\n\n---\n\n".join(parts)
    else:
        analysis_input = transcript[:60_000]

    lang_note = "(영어 자막 — 한국어로 번역 후 분석)" if language == "en" else ""

    prompt = f"""유튜브 영상 "{title}" {lang_note}의 자막을 분석해 아래 JSON 형식으로만 응답하세요.
JSON 이외의 텍스트는 절대 포함하지 마세요. 마크다운 코드블록(```)도 쓰지 마세요.

자막:
{analysis_input[:50_000]}

응답 형식:
{{
  "one_line_summary": "한 문장 핵심 요약",
  "keywords": ["키워드1", "키워드2", "키워드3", "키워드4", "키워드5"],
  "timeline": [
    {{"time": "0:00", "content": "시작 내용"}},
    {{"time": "시간", "content": "내용"}},
    {{"time": "시간", "content": "내용"}},
    {{"time": "시간", "content": "내용"}},
    {{"time": "끝부분", "content": "마무리 내용"}}
  ],
  "detailed_summary": "주요 인사이트와 상세 분석 (3-5단락, 단락 구분은 \\n\\n)",
  "action_items": ["실행 제안 1", "실행 제안 2", "실행 제안 3"]
}}"""

    log.info("Gemini에 최종 분석 요청 중...")
    raw = gemini_generate(prompt)
    log.info(f"Gemini 응답 수신 ({len(raw)}자)")

    try:
        m = re.search(r"\{[\s\S]*\}", raw)
        result = json.loads(m.group() if m else raw)
        log.info("JSON 파싱 성공")
        return result
    except Exception as e:
        log.error(f"JSON 파싱 실패: {e}\n응답 앞부분: {raw[:200]}")
        return {
            "one_line_summary": raw[:300] if raw else "분석 실패",
            "keywords": [],
            "timeline": [],
            "detailed_summary": raw or "상세 분석을 생성할 수 없습니다.",
            "action_items": [],
        }


def save_to_notion(_video_id: str, title: str, url: str, summary: dict) -> dict:
    if not notion or not NOTION_DATABASE_ID:
        raise HTTPException(500, "Notion API 키 또는 데이터베이스 ID가 설정되지 않았습니다.")
    log.info(f"노션 저장 시작: {title[:50]}")

    props: dict = {
        "이름": {"title": [{"text": {"content": title[:2000]}}]},
    }

    def para(text: str) -> dict:
        return {
            "object": "block", "type": "paragraph",
            "paragraph": {"rich_text": [{"type": "text", "text": {"content": text[:2000]}}]},
        }

    def h2(text: str) -> dict:
        return {
            "object": "block", "type": "heading_2",
            "heading_2": {"rich_text": [{"type": "text", "text": {"content": text}}]},
        }

    children: list[dict] = [
        {
            "object": "block", "type": "callout",
            "callout": {
                "rich_text": [{"type": "text", "text": {"content": summary.get("one_line_summary", "")[:2000]}}],
                "icon": {"emoji": "💡"},
                "color": "blue_background",
            },
        },
        para("🏷️  " + "   |   ".join(summary.get("keywords", []))),
    ]

    if summary.get("timeline"):
        children.append(h2("📍 타임라인 요약"))
        for item in summary["timeline"]:
            children.append({
                "object": "block", "type": "bulleted_list_item",
                "bulleted_list_item": {
                    "rich_text": [
                        {"type": "text", "text": {"content": f"[{item.get('time', '')}]  "},
                         "annotations": {"bold": True, "code": True}},
                        {"type": "text", "text": {"content": item.get("content", "")[:500]}},
                    ],
                },
            })

    children.append(h2("📝 상세 분석"))
    detailed = summary.get("detailed_summary", "")
    for para_text in (detailed.split("\n\n") if "\n\n" in detailed else [detailed]):
        if para_text.strip():
            for i in range(0, len(para_text), 1900):
                children.append(para(para_text[i:i + 1900]))

    if summary.get("action_items"):
        children.append(h2("✅ 액션 아이템"))
        for item in summary["action_items"]:
            children.append({
                "object": "block", "type": "to_do",
                "to_do": {
                    "rich_text": [{"type": "text", "text": {"content": item[:2000]}}],
                    "checked": False,
                },
            })

    children.append({"object": "block", "type": "bookmark", "bookmark": {"url": url}})

    try:
        page = notion.pages.create(
            parent={"database_id": NOTION_DATABASE_ID},
            properties=props,
            children=children[:100],
        )
        log.info(f"노션 저장 성공: {page['url']}")
        return {"page_id": page["id"], "page_url": page["url"]}
    except Exception as e:
        log.error(f"노션 pages.create 오류: {e}")
        raise


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/api/logs")
async def get_logs():
    return {"logs": list(log_buffer)}


@app.post("/api/logs/clear")
async def clear_logs():
    log_buffer.clear()
    return {"ok": True}


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    log_buffer.clear()
    url = req.youtube_url.strip()
    log.info(f"분석 요청: {url}")

    video_id = extract_video_id(url)
    if not video_id:
        log.error("유효하지 않은 YouTube URL")
        raise HTTPException(400, "올바른 유튜브 URL을 입력해주세요.")

    title = get_video_title(video_id)
    transcript, language = get_transcript(video_id)
    summary = summarize(transcript, language, title)

    notion_page_url: str | None = None
    notion_error: str | None = None
    try:
        result = save_to_notion(video_id, title, url, summary)
        notion_page_url = result["page_url"]
        log.info("전체 파이프라인 완료!")
    except HTTPException as e:
        notion_error = e.detail
        log.error(f"노션 저장 실패: {notion_error}")
    except Exception as e:
        notion_error = str(e)
        log.error(f"노션 저장 예외: {notion_error}")

    return {
        "success": True,
        "video_id": video_id,
        "title": title,
        "thumbnail": f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg",
        "youtube_url": url,
        "summary": summary,
        "notion_page_url": notion_page_url,
        "notion_error": notion_error,
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "gemini": bool(GEMINI_API_KEY),
        "notion": bool(NOTION_API_KEY and NOTION_DATABASE_ID),
    }


@app.get("/")
async def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
