from __future__ import annotations


CTW_SPECIAL_CHARACTERS = "'!?.:,*\"()·[]/"
CTW_NOT_ALLOWED = "×÷·"


def ctw_word_spotting_transcription(text: str) -> str:
    """Match the CTW1500 word-spotting GT transcription normalization."""
    transcription = str(text or "")
    if transcription[-2:] in {"'s", "'S"}:
        transcription = transcription[:-2]
    transcription = transcription.strip("-")
    for character in CTW_SPECIAL_CHARACTERS:
        transcription = transcription.replace(character, " ")
    return transcription.strip()


def is_ctw_word_spotting_eligible(text: str) -> bool:
    transcription = ctw_word_spotting_transcription(text)
    if " " in transcription:
        return False
    if len(transcription) < 3:
        return False
    for char in transcription:
        char_code = ord(char)
        valid = (
            ord("a") <= char_code <= ord("z")
            or ord("A") <= char_code <= ord("Z")
            or ord("À") <= char_code <= ord("ƿ")
            or ord("Ǆ") <= char_code <= ord("ɿ")
            or ord("Ά") <= char_code <= ord("Ͽ")
            or char == "-"
        )
        if char in CTW_NOT_ALLOWED or not valid:
            return False
    return True


def ctw_word_spotting_output(text: str) -> tuple[bool, str]:
    return is_ctw_word_spotting_eligible(text), ctw_word_spotting_transcription(text)
