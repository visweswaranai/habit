"""
SOVEREIGN — AI-Powered Habit Tracker (Backend API)
====================================================
Deploy target: Render (or any ASGI host). Talks to a Postgres database
(Supabase) via DATABASE_URL, and a separately-deployed frontend (Vercel)
over CORS.

Features:
  - Full habit CRUD + daily completion toggling
  - Midnight (00:00) reset job that logs any uncompleted habit as NOT_COMPLETED
  - Every-2-hours email reminder job (08:00-22:00) powered by OpenRouter AI
  - Monthly deep-analysis job (auto on the 1st, or triggered manually)
  - Performance stats endpoint for the frontend's Chart.js graph
  - AI Psychology Coach endpoint (on-demand, OpenRouter-powered)
  - Email delivery via the Resend HTTP API (no SMTP required)
  - Clean, plain-text structured AI output (no markdown asterisks/stars)

Run locally with:  uvicorn main:app --reload --port 8000
"""

import os
import re
import json
import logging
from datetime import datetime, date, timedelta
from contextlib import asynccontextmanager
from typing import Optional, List

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from sqlalchemy import (
    create_engine, Column, Integer, String, Boolean, Date, DateTime,
    ForeignKey
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

RESEND_API_KEY = os.getenv("RESEND_API_KEY", "")
RESEND_FROM = os.getenv("RESEND_FROM", "Sovereign <onboarding@resend.dev>")
RESEND_URL = "https://api.resend.com/emails"

USER_EMAIL = os.getenv("USER_EMAIL", "")
TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")

# Comma-separated list of allowed frontend origins, e.g.
# "https://your-app.vercel.app,https://your-custom-domain.com"
# Falls back to "*" (allow all) if not set, so local dev keeps working.
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
if _raw_origins == "*" or not _raw_origins:
    ALLOWED_ORIGINS = ["*"]
else:
    ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("habit-tracker")

if not OPENROUTER_API_KEY:
    logger.warning("OPENROUTER_API_KEY not set — AI features will return fallback responses.")
if not RESEND_API_KEY:
    logger.warning("RESEND_API_KEY not set — emails will not be sent.")

# ---------------------------------------------------------------------------
# Database setup — Postgres (Supabase) via DATABASE_URL, SQLite fallback
# ---------------------------------------------------------------------------
#
# Set DATABASE_URL to your Supabase Postgres connection string, e.g.:
#   postgresql://postgres:[PASSWORD]@db.[PROJECT-REF].supabase.co:5432/postgres
#
# If DATABASE_URL is not set at all, the app falls back to a local SQLite
# file so it still runs out of the box for local development/testing.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_raw_db_url = os.getenv("DATABASE_URL", "").strip()

if _raw_db_url:
    # Normalize the scheme SQLAlchemy expects, and force the psycopg (v3)
    # driver explicitly so it doesn't try to import psycopg2.
    db_url = _raw_db_url
    if db_url.startswith("postgres://"):
        db_url = "postgresql://" + db_url[len("postgres://"):]
    if db_url.startswith("postgresql://") and "+psycopg" not in db_url:
        db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)
    DATABASE_URL = db_url
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    logger.info("Using Postgres database (DATABASE_URL configured).")
else:
    DB_PATH = os.path.join(BASE_DIR, "habit_tracker.db")
    DATABASE_URL = f"sqlite:///{DB_PATH}"
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
    logger.warning("DATABASE_URL not set — falling back to local SQLite. Set DATABASE_URL "
                    "(your Supabase connection string) for production deployments.")

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Habit(Base):
    __tablename__ = "habits"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    category = Column(String, default="General")
    difficulty = Column(String, default="Medium")  # Easy / Medium / Hard
    xp_weight = Column(Integer, default=10)
    target_time = Column(String, default="")  # e.g. "07:00"
    is_completed_today = Column(Boolean, default=False)
    current_streak = Column(Integer, default=0)
    best_streak = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    archived = Column(Boolean, default=False)

    logs = relationship("HabitLog", back_populates="habit", cascade="all, delete-orphan")


class HabitLog(Base):
    __tablename__ = "habit_logs"

    id = Column(Integer, primary_key=True, index=True)
    habit_id = Column(Integer, ForeignKey("habits.id"))
    log_date = Column(Date, default=date.today, index=True)
    status = Column(String, default="COMPLETED")  # COMPLETED / NOT_COMPLETED
    xp_earned = Column(Integer, default=0)

    habit = relationship("Habit", back_populates="logs")


class AppMeta(Base):
    """Small key/value table for bookkeeping (e.g. last reset date, cached reports)."""
    __tablename__ = "app_meta"

    key = Column(String, primary_key=True)
    value = Column(String)


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_meta(db: Session, key: str, default: Optional[str] = None) -> Optional[str]:
    row = db.query(AppMeta).filter(AppMeta.key == key).first()
    return row.value if row else default


def set_meta(db: Session, key: str, value: str):
    row = db.query(AppMeta).filter(AppMeta.key == key).first()
    if row:
        row.value = value
    else:
        db.add(AppMeta(key=key, value=value))
    db.commit()


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class HabitCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    category: str = "General"
    difficulty: str = "Medium"
    xp_weight: int = 10
    target_time: str = ""


class HabitUpdate(BaseModel):
    title: Optional[str] = None
    category: Optional[str] = None
    difficulty: Optional[str] = None
    xp_weight: Optional[int] = None
    target_time: Optional[str] = None


class HabitOut(BaseModel):
    id: int
    title: str
    category: str
    difficulty: str
    xp_weight: int
    target_time: str
    is_completed_today: bool
    current_streak: int
    best_streak: int

    class Config:
        from_attributes = True


class CoachRequest(BaseModel):
    message: Optional[str] = None


# ---------------------------------------------------------------------------
# OpenRouter AI helpers
# ---------------------------------------------------------------------------
#
# The persona below is deliberately instructed to write plain, clean,
# well-structured text: short paragraphs, plain-text section labels like
# "Overview:" instead of markdown headings, plain "1)" numbering or a plain
# dash for lists, and explicitly NO markdown symbols (no **bold**, no
# asterisks, no #, no backticks). clean_ai_text() below is a safety net
# that strips any of those symbols even if the model ignores the instruction.

SYSTEM_PERSONA = (
    "You are Sovereign, an AI psychology coach inside a habit-tracking app. "
    "Your tone is that of a firm, experienced mentor: direct, encouraging, and "
    "grounded in real behavioral psychology — habit stacking, friction "
    "reduction, dopamine management, loss aversion, identity-based habits. "
    "You give specific, substantive advice tied to the person's actual habits, "
    "never generic filler like 'stay motivated' or 'you can do it'.\n\n"
    "Formatting rules, follow exactly:\n"
    "- Plain text only. Do not use markdown. Never use asterisks, pound "
    "signs, underscores, backticks, or any other special formatting symbols.\n"
    "- Do not bold or emphasize words with symbols of any kind.\n"
    "- For section titles, write the word followed by a colon on its own "
    "line, for example 'Overview:' — not a markdown heading.\n"
    "- For lists, start each line with a plain dash and a space ('- item'), "
    "or a number and a closing parenthesis ('1) item'). Never use asterisks "
    "as bullets.\n"
    "- Write in clear short paragraphs and line breaks. No emoji spam — at "
    "most one, only if it genuinely fits.\n"
    "- Keep sentences concrete and specific to the habits mentioned, not "
    "generic motivational language."
)


def clean_ai_text(text: str) -> str:
    """Safety net: strip markdown artifacts even if the model doesn't fully
    follow the plain-text instructions. Keeps the actual words intact."""
    if not text:
        return text
    # Remove bold/italic markers (**text**, *text*, __text__, _text_) but keep the inner text
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)", r"\1", text)
    # Markdown headings "## Heading" -> "Heading:"
    text = re.sub(r"^#{1,6}\s*(.+?)\s*$", lambda m: m.group(1).rstrip(":") + ":", text, flags=re.MULTILINE)
    # Markdown bullets "* item" or "• item" -> "- item"
    text = re.sub(r"^[ \t]*[*•][ \t]+", "- ", text, flags=re.MULTILINE)
    # Stray leftover asterisks, backticks, pound signs used as emphasis
    text = text.replace("`", "").replace("*", "")
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    # Collapse 3+ blank lines down to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def call_openrouter(system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
    """Call OpenRouter chat completion (OpenAI-compatible); return fallback text on failure."""
    if not OPENROUTER_API_KEY:
        return (
            "AI Coach is offline. No OpenRouter API key is configured. "
            "Add OPENROUTER_API_KEY to your environment and restart the server "
            "to unlock Sovereign's guidance."
        )
    try:
        response = httpx.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://sovereign-habit-tracker.app",
                "X-Title": "Sovereign Habit Tracker",
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.7,
                "max_tokens": max_tokens,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        raw = data["choices"][0]["message"]["content"].strip()
        return clean_ai_text(raw)
    except httpx.HTTPStatusError as e:
        logger.error(f"OpenRouter API error: {e.response.status_code} — {e.response.text[:300]}")
        return (
            "The AI Coach could not be reached right now due to an API error. "
            "Your tasks are still tracked normally. Try again in a moment."
        )
    except Exception as e:
        logger.error(f"OpenRouter call failed: {e}")
        return (
            "The AI Coach could not be reached right now. "
            "Your tasks are still tracked normally. Try again in a moment."
        )


def generate_reminder_email_body(pending_titles: List[str]) -> str:
    prompt = (
        "The person has these pending, not-yet-completed habits for today:\n"
        + "\n".join(f"- {t}" for t in pending_titles)
        + "\n\nWrite a short reminder message, under 110 words, in your Sovereign "
        "voice: firm, encouraging, grounded in behavioral psychology. Name the "
        "exact pending habits in plain sentences (do not just restate them as a "
        "bullet list — weave at least one into a sentence of real advice). End "
        "with one direct, specific call to action. Plain text only, following "
        "all the formatting rules you were given. Do not include a subject line."
    )
    return call_openrouter(SYSTEM_PERSONA, prompt, max_tokens=300)


def generate_daily_coaching(completed: List[str], pending: List[str]) -> str:
    prompt = (
        f"Today's status:\n"
        f"Completed ({len(completed)}): {', '.join(completed) if completed else 'none yet'}\n"
        f"Pending ({len(pending)}): {', '.join(pending) if pending else 'none, full clear'}\n\n"
        "Write a daily coaching message, 120 to 180 words, in your Sovereign "
        "voice. Apply at least one specific behavioral psychology technique "
        "(habit stacking, friction reduction, dopamine management, or loss "
        "aversion) directly to one of the pending habits above, by name. Be "
        "concrete: describe exactly what to do, not just that they should 'try "
        "harder'. Plain text only, following all the formatting rules you were "
        "given."
    )
    return call_openrouter(SYSTEM_PERSONA, prompt, max_tokens=400)


def generate_monthly_analysis(summary: dict) -> str:
    prompt = (
        "Here is a full month of habit tracking data as JSON:\n"
        f"{json.dumps(summary, indent=2)}\n\n"
        "Write a structured Monthly Deep Analysis report using exactly these "
        "four plain-text section labels, each on its own line followed by a "
        "colon, then its content below it:\n\n"
        "Overview:\n"
        "Two to three sentences summarizing the month's overall performance.\n\n"
        "Psychological Bottlenecks:\n"
        "A short list (dash-prefixed lines) naming specific habits and/or "
        "weekdays with high failure rates, and the likely psychological cause "
        "for each one (for example friction, low reward, poor stacking, timing "
        "conflicts).\n\n"
        "Wins To Reinforce:\n"
        "A short list (dash-prefixed lines) of what is working well and why.\n\n"
        "Action Plan For Next Month:\n"
        "A numbered list (use '1)', '2)' etc.) of 3 to 5 concrete, specific "
        "changes, each naming a specific habit and a specific psychological "
        "principle being applied.\n\n"
        "Keep the whole report under 400 words. Plain text only, following all "
        "the formatting rules you were given — no markdown headings, no "
        "asterisks, no bold."
    )
    return call_openrouter(SYSTEM_PERSONA, prompt, max_tokens=900)


# ---------------------------------------------------------------------------
# Resend email sending
# ---------------------------------------------------------------------------

def send_email(subject: str, body_text: str, body_html: Optional[str] = None) -> bool:
    if not (RESEND_API_KEY and USER_EMAIL):
        logger.warning("Resend not fully configured — skipping email send.")
        return False
    try:
        payload = {
            "from": RESEND_FROM,
            "to": [USER_EMAIL],
            "subject": subject,
            "text": body_text,
        }
        if body_html:
            payload["html"] = body_html

        response = httpx.post(
            RESEND_URL,
            headers={
                "Authorization": f"Bearer {RESEND_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=20.0,
        )
        if response.status_code >= 400:
            logger.error(f"Resend API error {response.status_code}: {response.text[:400]}")
            return False
        logger.info(f"Email sent via Resend: {subject}")
        return True
    except Exception as e:
        logger.error(f"Failed to send email via Resend: {e}")
        return False


def build_reminder_html(pending_titles: List[str], ai_body: str) -> str:
    items = "".join(f"<li style='margin-bottom:6px;'>{t}</li>" for t in pending_titles)
    body_html = ai_body.replace("\n", "<br>")
    return f"""
    <div style="background:#07070b;padding:32px;font-family:'Segoe UI',Arial,sans-serif;color:#e5e5f0;">
      <div style="max-width:520px;margin:0 auto;background:rgba(18,18,28,0.95);border:1px solid #8b5cf6;
                  border-radius:12px;padding:28px;box-shadow:0 0 24px rgba(139,92,246,0.35);">
        <h2 style="color:#8b5cf6;letter-spacing:2px;margin-top:0;">SOVEREIGN REMINDER</h2>
        <p style="line-height:1.6;">{body_html}</p>
        <h3 style="color:#ff2a5f;margin-bottom:8px;">PENDING TASKS</h3>
        <ul style="color:#ff2a5f;padding-left:20px;">{items}</ul>
        <p style="color:#555;font-size:12px;margin-top:24px;">Habit Tracker AI — rank up or stay behind.</p>
      </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Core scheduled jobs
# ---------------------------------------------------------------------------

def job_midnight_reset():
    """Runs at 00:00 local time. Logs NOT_COMPLETED for unfinished habits,
    updates streaks, then resets all habits for the new day."""
    db = SessionLocal()
    try:
        yesterday = date.today() - timedelta(days=1)
        habits = db.query(Habit).filter(Habit.archived == False).all()
        logger.info(f"[Midnight Reset] Processing {len(habits)} habits for {yesterday}")

        for habit in habits:
            already_logged = (
                db.query(HabitLog)
                .filter(HabitLog.habit_id == habit.id, HabitLog.log_date == yesterday)
                .first()
            )
            if already_logged:
                pass  # completion was already logged at toggle-time
            elif habit.is_completed_today:
                db.add(HabitLog(
                    habit_id=habit.id, log_date=yesterday,
                    status="COMPLETED", xp_earned=habit.xp_weight,
                ))
            else:
                db.add(HabitLog(
                    habit_id=habit.id, log_date=yesterday,
                    status="NOT_COMPLETED", xp_earned=0,
                ))

            if habit.is_completed_today:
                habit.current_streak += 1
                habit.best_streak = max(habit.best_streak, habit.current_streak)
            else:
                habit.current_streak = 0

            habit.is_completed_today = False

        set_meta(db, "last_midnight_reset", str(date.today()))
        db.commit()
        logger.info("[Midnight Reset] Complete. All habits reset for new day.")
    except Exception as e:
        logger.error(f"[Midnight Reset] Failed: {e}")
        db.rollback()
    finally:
        db.close()


def job_two_hour_reminder():
    """Runs every 2 hours between 08:00-22:00. Emails pending tasks via OpenRouter + Resend."""
    db = SessionLocal()
    try:
        pending = (
            db.query(Habit)
            .filter(Habit.archived == False, Habit.is_completed_today == False)
            .all()
        )
        if not pending:
            logger.info("[2H Reminder] No pending tasks — skipping email.")
            return

        titles = [h.title for h in pending]
        ai_body = generate_reminder_email_body(titles)
        html = build_reminder_html(titles, ai_body)
        sent = send_email(
            subject=f"{len(titles)} task(s) pending — Sovereign's reminder",
            body_text=ai_body + "\n\nPending:\n" + "\n".join(f"- {t}" for t in titles),
            body_html=html,
        )
        logger.info(f"[2H Reminder] Email sent={sent} for {len(titles)} pending habits.")
    except Exception as e:
        logger.error(f"[2H Reminder] Failed: {e}")
    finally:
        db.close()


def job_monthly_analysis():
    """Runs on the 1st of each month. Builds a full-month summary and emails
    an OpenRouter-generated structured action plan."""
    db = SessionLocal()
    try:
        today = date.today()
        first_of_this_month = today.replace(day=1)
        last_month_end = first_of_this_month - timedelta(days=1)
        last_month_start = last_month_end.replace(day=1)

        logs = (
            db.query(HabitLog)
            .filter(HabitLog.log_date >= last_month_start, HabitLog.log_date <= last_month_end)
            .all()
        )
        if not logs:
            logger.info("[Monthly Analysis] No logs for last month — skipping.")
            return

        habit_map = {h.id: h.title for h in db.query(Habit).all()}
        per_habit = {}
        per_weekday = {i: {"completed": 0, "missed": 0} for i in range(7)}

        for log in logs:
            title = habit_map.get(log.habit_id, f"Habit {log.habit_id}")
            per_habit.setdefault(title, {"completed": 0, "missed": 0})
            weekday = log.log_date.weekday()
            if log.status == "COMPLETED":
                per_habit[title]["completed"] += 1
                per_weekday[weekday]["completed"] += 1
            else:
                per_habit[title]["missed"] += 1
                per_weekday[weekday]["missed"] += 1

        summary = {
            "month": last_month_start.strftime("%B %Y"),
            "per_habit": per_habit,
            "per_weekday": {
                ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][k]: v
                for k, v in per_weekday.items()
            },
        }

        report_text = generate_monthly_analysis(summary)
        set_meta(db, f"monthly_report_{last_month_start.strftime('%Y_%m')}", report_text)

        html_body = report_text.replace("\n", "<br>")
        html = f"""
        <div style="background:#07070b;padding:32px;font-family:'Segoe UI',Arial,sans-serif;color:#e5e5f0;">
          <div style="max-width:600px;margin:0 auto;background:rgba(18,18,28,0.95);border:1px solid #00f0ff;
                      border-radius:12px;padding:28px;">
            <h2 style="color:#00f0ff;">MONTHLY DEEP ANALYSIS — {summary['month']}</h2>
            <p style="white-space:pre-wrap;line-height:1.6;">{html_body}</p>
          </div>
        </div>
        """
        send_email(
            subject=f"Monthly Deep Analysis — {summary['month']}",
            body_text=report_text,
            body_html=html,
        )
        logger.info("[Monthly Analysis] Report generated and emailed.")
    except Exception as e:
        logger.error(f"[Monthly Analysis] Failed: {e}")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Scheduler setup
# ---------------------------------------------------------------------------

scheduler = BackgroundScheduler(timezone=TIMEZONE)


def start_scheduler():
    scheduler.add_job(
        job_midnight_reset, CronTrigger(hour=0, minute=0, timezone=TIMEZONE),
        id="midnight_reset", replace_existing=True,
    )
    scheduler.add_job(
        job_two_hour_reminder,
        CronTrigger(hour="8,10,12,14,16,18,20,22", minute=0, timezone=TIMEZONE),
        id="two_hour_reminder", replace_existing=True,
    )
    scheduler.add_job(
        job_monthly_analysis, CronTrigger(day=1, hour=0, minute=5, timezone=TIMEZONE),
        id="monthly_analysis", replace_existing=True,
    )
    scheduler.start()
    logger.info(f"Scheduler started (timezone={TIMEZONE}). Jobs: {[j.id for j in scheduler.get_jobs()]}")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    start_scheduler()
    yield
    scheduler.shutdown(wait=False)


app = FastAPI(title="Sovereign Habit Tracker API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "service": "Sovereign Habit Tracker API"}


@app.get("/api/health")
def health():
    return {"status": "ok"}


# --- Habit CRUD -------------------------------------------------------------

@app.get("/api/habits", response_model=List[HabitOut])
def list_habits(db: Session = Depends(get_db)):
    return db.query(Habit).filter(Habit.archived == False).order_by(Habit.created_at).all()


@app.post("/api/habits", response_model=HabitOut)
def create_habit(payload: HabitCreate, db: Session = Depends(get_db)):
    habit = Habit(**payload.model_dump())
    db.add(habit)
    db.commit()
    db.refresh(habit)
    return habit


@app.put("/api/habits/{habit_id}", response_model=HabitOut)
def update_habit(habit_id: int, payload: HabitUpdate, db: Session = Depends(get_db)):
    habit = db.query(Habit).filter(Habit.id == habit_id).first()
    if not habit:
        raise HTTPException(status_code=404, detail="Habit not found")
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(habit, field, value)
    db.commit()
    db.refresh(habit)
    return habit


@app.delete("/api/habits/{habit_id}")
def delete_habit(habit_id: int, db: Session = Depends(get_db)):
    habit = db.query(Habit).filter(Habit.id == habit_id).first()
    if not habit:
        raise HTTPException(status_code=404, detail="Habit not found")
    habit.archived = True
    db.commit()
    return {"ok": True}


@app.post("/api/habits/{habit_id}/toggle", response_model=HabitOut)
def toggle_habit(habit_id: int, db: Session = Depends(get_db)):
    habit = db.query(Habit).filter(Habit.id == habit_id).first()
    if not habit:
        raise HTTPException(status_code=404, detail="Habit not found")

    habit.is_completed_today = not habit.is_completed_today
    today = date.today()

    existing_log = (
        db.query(HabitLog)
        .filter(HabitLog.habit_id == habit.id, HabitLog.log_date == today)
        .first()
    )
    if habit.is_completed_today:
        if existing_log:
            existing_log.status = "COMPLETED"
            existing_log.xp_earned = habit.xp_weight
        else:
            db.add(HabitLog(
                habit_id=habit.id, log_date=today,
                status="COMPLETED", xp_earned=habit.xp_weight,
            ))
    else:
        if existing_log:
            db.delete(existing_log)

    db.commit()
    db.refresh(habit)
    return habit


# --- Stats / Performance Graph ----------------------------------------------

@app.get("/api/stats")
def get_stats(days: int = 7, db: Session = Depends(get_db)):
    if days not in (7, 14, 30):
        days = 7

    today = date.today()
    start_date = today - timedelta(days=days - 1)

    active_habit_ids = [h.id for h in db.query(Habit).filter(Habit.archived == False).all()]
    total_habits = len(active_habit_ids) or 1

    results = []
    for i in range(days):
        d = start_date + timedelta(days=i)
        if d == today:
            completed_count = (
                db.query(Habit)
                .filter(Habit.archived == False, Habit.is_completed_today == True)
                .count()
            )
        else:
            completed_count = (
                db.query(HabitLog)
                .filter(HabitLog.log_date == d, HabitLog.status == "COMPLETED")
                .count()
            )
        pct = round((completed_count / total_habits) * 100)
        results.append({"date": d.isoformat(), "completion_pct": pct})

    return {"days": days, "data": results}


@app.get("/api/overview")
def get_overview(db: Session = Depends(get_db)):
    habits = db.query(Habit).filter(Habit.archived == False).all()
    total = len(habits)
    completed = sum(1 for h in habits if h.is_completed_today)
    pct = round((completed / total) * 100) if total else 0
    best_streak = max((h.current_streak for h in habits), default=0)
    total_xp_today = sum(h.xp_weight for h in habits if h.is_completed_today)
    return {
        "total_habits": total,
        "completed_today": completed,
        "pending_today": total - completed,
        "completion_pct": pct,
        "top_current_streak": best_streak,
        "xp_today": total_xp_today,
    }


@app.get("/api/history")
def get_history(limit: int = 50, db: Session = Depends(get_db)):
    logs = (
        db.query(HabitLog)
        .join(Habit)
        .order_by(HabitLog.log_date.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": log.id,
            "habit_title": log.habit.title,
            "date": log.log_date.isoformat(),
            "status": log.status,
            "xp_earned": log.xp_earned,
        }
        for log in logs
    ]


@app.get("/api/history/calendar")
def get_history_calendar(year: int, month: int, db: Session = Depends(get_db)):
    """Per-day completion % for a given calendar month, for the History page heatmap."""
    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)

    total_habits = db.query(Habit).filter(Habit.archived == False).count() or 1
    logs = (
        db.query(HabitLog)
        .filter(HabitLog.log_date >= start, HabitLog.log_date <= end)
        .all()
    )
    by_day = {}
    for log in logs:
        d = log.log_date.isoformat()
        by_day.setdefault(d, {"completed": 0, "missed": 0})
        if log.status == "COMPLETED":
            by_day[d]["completed"] += 1
        else:
            by_day[d]["missed"] += 1

    days_out = []
    cur = start
    while cur <= end:
        key = cur.isoformat()
        info = by_day.get(key, {"completed": 0, "missed": 0})
        pct = round((info["completed"] / total_habits) * 100) if (info["completed"] or info["missed"]) else None
        days_out.append({"date": key, "completed": info["completed"], "missed": info["missed"], "pct": pct})
        cur += timedelta(days=1)

    return {"year": year, "month": month, "days": days_out}


# --- AI Coach ----------------------------------------------------------------

@app.post("/api/coach/daily")
def coach_daily(db: Session = Depends(get_db)):
    habits = db.query(Habit).filter(Habit.archived == False).all()
    completed = [h.title for h in habits if h.is_completed_today]
    pending = [h.title for h in habits if not h.is_completed_today]
    message = generate_daily_coaching(completed, pending)
    return {"message": message, "completed": completed, "pending": pending}


@app.post("/api/coach/chat")
def coach_chat(payload: CoachRequest, db: Session = Depends(get_db)):
    habits = db.query(Habit).filter(Habit.archived == False).all()
    completed = [h.title for h in habits if h.is_completed_today]
    pending = [h.title for h in habits if not h.is_completed_today]
    context = (
        f"Current status — completed: {', '.join(completed) or 'none'}; "
        f"pending: {', '.join(pending) or 'none'}.\n\n"
        f"The person says: {payload.message or '(no message, give general encouragement)'}\n\n"
        "Reply in plain text, following all the formatting rules you were given."
    )
    reply = call_openrouter(SYSTEM_PERSONA, context, max_tokens=350)
    return {"reply": reply}


@app.get("/api/coach/monthly")
def coach_monthly_latest(db: Session = Depends(get_db)):
    """Return the most recently generated monthly report, if any."""
    row = (
        db.query(AppMeta)
        .filter(AppMeta.key.like("monthly_report_%"))
        .order_by(AppMeta.key.desc())
        .first()
    )
    if not row:
        return {"report": None}
    return {"report": row.value, "key": row.key}


@app.post("/api/coach/monthly/generate")
def coach_monthly_generate():
    """Manually trigger the monthly analysis job on demand."""
    job_monthly_analysis()
    return {"ok": True}


# --- Manual job triggers (useful for testing without waiting for the clock) --

@app.post("/api/jobs/run-midnight-reset")
def manual_midnight_reset():
    job_midnight_reset()
    return {"ok": True, "message": "Midnight reset executed manually."}


@app.post("/api/jobs/run-reminder")
def manual_reminder():
    job_two_hour_reminder()
    return {"ok": True, "message": "Reminder job executed manually."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=True)
