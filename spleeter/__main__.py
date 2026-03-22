#!/usr/bin/env python
# coding: utf8

"""
Spleeter - Vocal extractor CLI.

USAGE: python -m spleeter separate ...
       python -m spleeter [--version]
"""

from os.path import join
from tempfile import gettempdir
from typing import List, Optional

from typer import Argument, Exit, Option, Typer, echo

from . import SpleeterError
from .audio import Codec
from .utils.logging import configure_logger, logger

spleeter: Typer = Typer(
    add_completion=False,
    no_args_is_help=True,
    short_help="-h",
    help="Spleeter: extract vocals from audio files.",
)


def version_callback(value: bool):
    if value:
        from importlib.metadata import version
        echo(f"Spleeter Version: {version('spleeter')}")
        raise Exit()


@spleeter.callback()
def default(
    version: bool = Option(
        None,
        "--version",
        callback=version_callback,
        is_eager=True,
        help="Return Spleeter version",
    ),
) -> None:
    pass


@spleeter.command(no_args_is_help=True)
def separate(
    files: List[str] = Argument(
        ...,
        help="Audio file(s) to extract vocals from",
    ),
    output_path: str = Option(
        join(gettempdir(), "separated_audio"),
        "--output_path", "-o",
        help="Directory to write output files to",
    ),
    adapter: str = Option(
        "spleeter.audio.ffmpeg.FFMPEGProcessAudioAdapter",
        "--adapter", "-a",
        help="Audio adapter to use for I/O",
    ),
    offset: float = Option(0.0, "--offset", "-s", help="Start offset in seconds"),
    duration: float = Option(600.0, "--duration", "-d", help="Max duration in seconds"),
    codec: Codec = Option(Codec.WAV, "--codec", "-c", help="Output audio codec"),
    bitrate: str = Option("128k", "--bitrate", "-b", help="Output audio bitrate"),
    filename_format: str = Option(
        "{filename}/{instrument}.{codec}",
        "--filename_format", "-f",
        help="Output filename template (variables: {filename}, {instrument}, {codec})",
    ),
    mwf: bool = Option(False, "--mwf", help="Use multichannel Wiener filtering"),
    verbose: bool = Option(False, "--verbose", help="Enable verbose logs"),
) -> None:
    """Extract vocals (and accompaniment) from audio file(s)."""
    from .audio.adapter import AudioAdapter
    from .separator import Separator

    configure_logger(verbose)
    audio_adapter = AudioAdapter.get(adapter)
    separator = Separator("spleeter:2stems", MWF=mwf)

    for filename in files:
        separator.separate_to_file(
            filename,
            output_path,
            audio_adapter=audio_adapter,
            offset=offset,
            duration=duration,
            codec=codec,
            bitrate=bitrate,
            filename_format=filename_format,
            synchronous=False,
        )
    separator.join()


def entrypoint():
    """Application entrypoint."""
    try:
        spleeter()
    except SpleeterError as e:
        logger.error(e)


if __name__ == "__main__":
    entrypoint()
