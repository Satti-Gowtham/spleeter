#!/usr/bin/env python
# coding: utf8

"""
This package provides the core model builder for vocal source separation.
The EstimatorSpecBuilder builds a U-Net based separation model in TF graph mode.
"""

import importlib
from typing import Any, Dict, Optional, Tuple

# pyright: reportMissingImports=false
# pylint: disable=import-error
import tensorflow as tf  # type: ignore
from tensorflow.signal import hann_window, inverse_stft, stft  # type: ignore

from ..utils.tensor import pad_and_partition, pad_and_reshape

# pylint: enable=import-error

__email__ = "spleeter@deezer.com"
__author__ = "Deezer Research"
__license__ = "MIT License"


placeholder = tf.compat.v1.placeholder


def get_model_function(model_type):
    """
    Get the model function given a dotted path string like "unet.unet".
    """
    relative_path_to_module = ".".join(model_type.split(".")[:-1])
    model_name = model_type.split(".")[-1]
    main_module = ".".join((__name__, "functions"))
    path_to_module = f"{main_module}.{relative_path_to_module}"
    module = importlib.import_module(path_to_module)
    return getattr(module, model_name)


class InputProvider(object):
    def __init__(self, params):
        self.params = params

    def get_input_dict_placeholders(self):
        raise NotImplementedError()

    @property
    def input_names(self):
        raise NotImplementedError()

    def get_feed_dict(self, features, *args):
        raise NotImplementedError()


class WaveformInputProvider(InputProvider):
    @property
    def input_names(self):
        return ["audio_id", "waveform"]

    def get_input_dict_placeholders(self):
        shape = (None, self.params["n_channels"])
        features = {
            "waveform": placeholder(tf.float32, shape=shape, name="waveform"),
            "audio_id": placeholder(tf.string, name="audio_id"),
        }
        return features

    def get_feed_dict(self, features, waveform, audio_id):
        return {features["audio_id"]: audio_id, features["waveform"]: waveform}


class InputProviderFactory(object):
    @staticmethod
    def get(params):
        return WaveformInputProvider(params)


class EstimatorSpecBuilder(object):
    """
    Builds a U-Net based source separation graph in TF1 graph mode.
    Used for inference (separation) only.
    """

    DEFAULT_MODEL = "unet.unet"
    WINDOW_COMPENSATION_FACTOR = 2.0 / 3.0
    EPSILON = 1e-10

    def __init__(self, features: Dict, params: Dict) -> None:
        self._features = features
        self._params = params
        self._mix_name = params["mix_name"]
        self._instruments = params["instrument_list"]
        self._n_channels = params["n_channels"]
        self._T = params["T"]
        self._F = params["F"]
        self._frame_length = params["frame_length"]
        self._frame_step = params["frame_step"]

    def _build_model_outputs(self):
        input_tensor = self.spectrogram_feature
        model = self._params.get("model", None)
        model_type = model.get("type", self.DEFAULT_MODEL) if model else self.DEFAULT_MODEL
        try:
            apply_model = get_model_function(model_type)
        except ModuleNotFoundError:
            raise ValueError(f"No model function {model_type} found")
        self._model_outputs = apply_model(
            input_tensor, self._instruments, self._params["model"]["params"]
        )

    @property
    def instruments(self):
        return self._instruments

    @property
    def stft_name(self):
        return f"{self._mix_name}_stft"

    @property
    def spectrogram_name(self):
        return f"{self._mix_name}_spectrogram"

    def _build_stft_feature(self):
        stft_name = self.stft_name
        spec_name = self.spectrogram_name
        if stft_name not in self._features:
            waveform = tf.concat(
                [
                    tf.zeros((self._frame_length, self._n_channels)),
                    self._features["waveform"],
                ],
                0,
            )
            stft_feature = tf.transpose(
                stft(
                    tf.transpose(waveform),
                    self._frame_length,
                    self._frame_step,
                    window_fn=lambda frame_length, dtype: (
                        hann_window(frame_length, periodic=True, dtype=dtype)
                    ),
                    pad_end=True,
                ),
                perm=[1, 2, 0],
            )
            self._features[f"{self._mix_name}_stft"] = stft_feature
        if spec_name not in self._features:
            self._features[spec_name] = tf.abs(
                pad_and_partition(self._features[stft_name], self._T)
            )[:, :, : self._F, :]

    @property
    def model_outputs(self):
        if not hasattr(self, "_model_outputs"):
            self._build_model_outputs()
        return self._model_outputs

    @property
    def outputs(self):
        if not hasattr(self, "_outputs"):
            self._build_outputs()
        return self._outputs

    @property
    def stft_feature(self):
        if self.stft_name not in self._features:
            self._build_stft_feature()
        return self._features[self.stft_name]

    @property
    def spectrogram_feature(self):
        if self.spectrogram_name not in self._features:
            self._build_stft_feature()
        return self._features[self.spectrogram_name]

    @property
    def masks(self):
        if not hasattr(self, "_masks"):
            self._build_masks()
        return self._masks

    @property
    def masked_stfts(self):
        if not hasattr(self, "_masked_stfts"):
            self._build_masked_stfts()
        return self._masked_stfts

    def _inverse_stft(
        self, stft_t: tf.Tensor, time_crop: Optional[Any] = None
    ) -> tf.Tensor:
        inversed = (
            inverse_stft(
                tf.transpose(stft_t, perm=[2, 0, 1]),
                self._frame_length,
                self._frame_step,
                window_fn=lambda frame_length, dtype: (
                    hann_window(frame_length, periodic=True, dtype=dtype)
                ),
            )
            * self.WINDOW_COMPENSATION_FACTOR
        )
        reshaped = tf.transpose(inversed)
        if time_crop is None:
            time_crop = tf.shape(self._features["waveform"])[0]
        return reshaped[self._frame_length : self._frame_length + time_crop, :]

    def _build_mwf_output_waveform(self) -> Dict:
        """Perform separation with multichannel Wiener Filtering (optional)."""
        import norbert  # type: ignore  # pylint: disable=import-error

        output_dict = self.model_outputs
        x = self.stft_feature
        v = tf.stack(
            [
                pad_and_reshape(
                    output_dict[f"{instrument}_spectrogram"],
                    self._frame_length,
                    self._F,
                )[: tf.shape(x)[0], ...]
                for instrument in self._instruments
            ],
            axis=3,
        )
        input_args = [v, x]
        stft_function = (
            tf.py_function(
                lambda v, x: norbert.wiener(v.numpy(), x.numpy()),
                input_args,
                tf.complex64,
            ),
        )
        return {
            instrument: self._inverse_stft(stft_function[0][:, :, :, k])
            for k, instrument in enumerate(self._instruments)
        }

    def _extend_mask(self, mask: tf.Tensor) -> tf.Tensor:
        extension = self._params["mask_extension"]
        if extension == "average":
            extension_row = tf.reduce_mean(mask, axis=2, keepdims=True)
        elif extension == "zeros":
            mask_shape = tf.shape(mask)
            extension_row = tf.zeros((mask_shape[0], mask_shape[1], 1, mask_shape[-1]))
        else:
            raise ValueError(f"Invalid mask_extension parameter {extension}")
        n_extra_row = self._frame_length // 2 + 1 - self._F
        extension = tf.tile(extension_row, [1, 1, n_extra_row, 1])
        return tf.concat([mask, extension], axis=2)

    def _build_masks(self):
        output_dict = self.model_outputs
        stft_feature = self.stft_feature
        separation_exponent = self._params["separation_exponent"]
        output_sum = (
            tf.reduce_sum(
                [e ** separation_exponent for e in output_dict.values()], axis=0
            )
            + self.EPSILON
        )
        out = {}
        for instrument in self._instruments:
            output = output_dict[f"{instrument}_spectrogram"]
            instrument_mask = (
                output ** separation_exponent + (self.EPSILON / len(output_dict))
            ) / output_sum
            instrument_mask = self._extend_mask(instrument_mask)
            old_shape = tf.shape(instrument_mask)
            new_shape = tf.concat(
                [[old_shape[0] * old_shape[1]], old_shape[2:]], axis=0
            )
            instrument_mask = tf.reshape(instrument_mask, new_shape)
            instrument_mask = instrument_mask[: tf.shape(stft_feature)[0], ...]
            out[instrument] = instrument_mask
        self._masks = out

    def _build_masked_stfts(self):
        input_stft = self.stft_feature
        out = {}
        for instrument, mask in self.masks.items():
            out[instrument] = tf.cast(mask, dtype=tf.complex64) * input_stft
        self._masked_stfts = out

    def _build_manual_output_waveform(self, masked_stft: Dict) -> Dict:
        output_waveform = {}
        for instrument, stft_data in masked_stft.items():
            output_waveform[instrument] = self._inverse_stft(stft_data)
        return output_waveform

    def _build_output_waveform(self, masked_stft: Dict) -> Dict:
        if self._params.get("MWF", False):
            return self._build_mwf_output_waveform()
        return self._build_manual_output_waveform(masked_stft)

    def _build_outputs(self):
        self._outputs = self._build_output_waveform(self.masked_stfts)
        if "audio_id" in self._features:
            self._outputs["audio_id"] = self._features["audio_id"]
