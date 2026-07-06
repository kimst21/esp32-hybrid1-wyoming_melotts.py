import asyncio, os, tempfile, logging
from functools import partial
import soundfile as sf
from melo.api import TTS
from wyoming.server import AsyncServer, AsyncEventHandler
from wyoming.event import Event
from wyoming.info import Attribution, Info, TtsProgram, TtsVoice, Describe
from wyoming.tts import Synthesize
from wyoming.audio import AudioChunk, AudioStart, AudioStop

LANG="KR"; SPEED=1.0; URI="tcp://0.0.0.0:10210"
ATTR = Attribution(name="MeloTTS", url="https://github.com/myshell-ai/MeloTTS")
INFO = Info(tts=[TtsProgram(name="melotts", description="MeloTTS Korean", installed=True,
    version="1.0", attribution=ATTR,
    voices=[TtsVoice(name="KR", description="Korean", installed=True, version=None,
        attribution=ATTR, languages=["ko"])])])

class H(AsyncEventHandler):
    def __init__(self,*a, model, spk, **k):
        super().__init__(*a,**k); self.model=model; self.spk=spk
    def synth(self, text):
        p = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        try:
            self.model.tts_to_file(text, self.spk, p, speed=SPEED)
            d, sr = sf.read(p, dtype="int16")
            if d.ndim>1: d=d[:,0]
            return d.tobytes(), sr
        finally: os.remove(p)
    async def handle_event(self, e: Event)->bool:
        if Describe.is_type(e.type):
            await self.write_event(INFO.event()); return True
        if Synthesize.is_type(e.type):
            t = Synthesize.from_event(e).text
            pcm, rate = await asyncio.get_event_loop().run_in_executor(None, self.synth, t)
            await self.write_event(AudioStart(rate=rate, width=2, channels=1).event())
            for i in range(0, len(pcm), 2048):
                await self.write_event(AudioChunk(audio=pcm[i:i+2048], rate=rate, width=2, channels=1).event())
            await self.write_event(AudioStop().event()); return True
        return True

async def main():
    logging.basicConfig(level=logging.INFO)
    model = TTS(language=LANG, device="cpu"); spk = model.hps.data.spk2id[LANG]
    w = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    model.tts_to_file("준비 완료", spk, w, speed=SPEED); os.remove(w)   # 워밍업
    logging.info("워밍업 완료. %s 대기", URI)
    await AsyncServer.from_uri(URI).run(partial(H, model=model, spk=spk))

if __name__=="__main__": asyncio.run(main())
