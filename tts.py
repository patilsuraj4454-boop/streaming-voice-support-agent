"""Turning a written reply into speakable chunks.

A streaming voice pipeline does not wait for a whole paragraph before it
starts speaking.  It sends the reply to the speech synthesiser a sentence
at a time, which keeps the first audio fast and gives the caller natural
places to interrupt.  This module models that chunking and the barge-in
behaviour that goes with it, without needing any audio hardware.
"""

import re
from dataclasses import dataclass, field


DEFAULT_MAX_CHUNK_LENGTH = 120

# Split after sentence-ending punctuation, keeping the punctuation with
# the sentence it belongs to.
SENTENCE_PATTERN = re.compile(r"[^.!?]+[.!?]*")


def split_sentences(text):
    """Split ``text`` into sentences, dropping empty fragments."""
    if not text:
        return []
    sentences = []
    for fragment in SENTENCE_PATTERN.findall(str(text)):
        cleaned = fragment.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def _split_long_sentence(sentence, max_length):
    """Break an over-long sentence at clause or word boundaries.

    Commas and conjunctions are preferred break points because they are
    where a speaker would naturally pause.  A single word longer than the
    limit is left whole rather than being cut in half.
    """
    pieces = []
    remaining = sentence.strip()
    while len(remaining) > max_length:
        window = remaining[:max_length]
        cut = window.rfind(", ")
        if cut < max_length // 3:
            cut = window.rfind(" ")
        if cut <= 0:
            break
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def chunk_reply(reply, max_length=DEFAULT_MAX_CHUNK_LENGTH):
    """Split a reply into chunks suitable for streaming speech.

    Short replies stay as one chunk per sentence.  A very long sentence
    is split further so that no single chunk keeps the caller waiting.
    """
    chunks = []
    for sentence in split_sentences(reply):
        if len(sentence) <= max_length:
            chunks.append(sentence)
        else:
            chunks.extend(_split_long_sentence(sentence, max_length))
    return chunks


@dataclass
class SpeechResult:
    """The outcome of speaking a reply, possibly interrupted."""

    chunks: list = field(default_factory=list)
    spoken_chunks: list = field(default_factory=list)
    interrupted: bool = False

    @property
    def spoken_text(self):
        """The part of the reply the caller actually heard."""
        return " ".join(self.spoken_chunks)

    @property
    def unspoken_chunks(self):
        """Chunks that were planned but never reached the caller."""
        return self.chunks[len(self.spoken_chunks):]


def speak(reply, barge_in_after_chunks=None, max_length=DEFAULT_MAX_CHUNK_LENGTH):
    """Simulate speaking ``reply`` chunk by chunk.

    ``barge_in_after_chunks`` models the caller interrupting: after that
    many chunks have been spoken, playback stops and the result is marked
    as interrupted.  Passing zero means the caller cut in immediately.
    """
    chunks = chunk_reply(reply, max_length=max_length)
    spoken = []
    interrupted = False
    for index, chunk in enumerate(chunks):
        if barge_in_after_chunks is not None and index >= barge_in_after_chunks:
            interrupted = True
            break
        spoken.append(chunk)
    return SpeechResult(chunks=chunks, spoken_chunks=spoken, interrupted=interrupted)
