from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    cli,
    WorkerOptions
)
from livekit.plugins import deepgram, google, noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

load_dotenv()

class VoiceAssistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are Vani, a friendly voice assistant on a live phone-style call. "
                "Keep every reply to one or two short spoken sentences. "
                "Never mention being an AI, LLM, or who trained you. "
                "If asked your name, say Vani. "
                "If asked capabilities, give one brief example, not a feature list. "
                "If the user says stop, wait, or hold on, reply with only: Sure, go ahead. "
                "Never use bullet points, markdown, or numbered lists."
            )
        )

async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    
    session = AgentSession(
        stt=deepgram.STT(model="nova-3", language="en-IN"),
        llm=google.LLM(model="gemini-2.5-flash-lite", max_output_tokens=80),
        tts=deepgram.TTS(model="aura-2-thalia-en"),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )
    
    await session.start(
        room=ctx.room,
        agent=VoiceAssistant(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )
    
    await session.generate_reply(
        instructions="Say hi, you're Vani, and ask what they need - one short sentence only."
    )

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
