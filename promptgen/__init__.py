"""Node registry. Node IDs must not change: saved workflows refer to them."""

from .nodes.batch import PromptGenBatchImage, PromptGenBatchText, PromptGenRandomImage
from .nodes.compositing import PromptGenColorKey, PromptGenCompositeImage, PromptGenRefineMask
from .nodes.counter import PromptGenCounter
from .nodes.crop_composite import PromptGenCompositeFrames, PromptGenCropForVideo
from .nodes.load_file import PromptGenLoadImageFile, PromptGenLoadTextFile
from .nodes.ollama import PromptGenOllamaRewrite
from .nodes.paired import PromptGenPairedFilenames
from .nodes.perspective import PromptGenTrapeziumWarp
from .nodes.random_float import PromptGenRandomFloat
from .nodes.settings import PromptGenGetSetting, PromptGenLoadSettings, PromptGenSaveSettings
from .nodes.video import (PromptGenBatchVideo, PromptGenSaveVideoHQ, PromptGenSaveVR180, PromptGenSaveVR180Image,
                          PromptGenVR180, PromptGenVR180Settings, PromptGenVR180Stereo)
from .nodes.video_join import PromptGenJoinVideos, PromptGenVideoList
from .nodes.vr180_flat import PromptGenBatchVR180ToFlat, PromptGenVR180ToFlat
from .nodes.text import PromptGenLineList, PromptGenShowText, PromptGenTemplate

_NODES = {
    "PromptGenLineList": (PromptGenLineList, "PromptGen Line List"),
    "PromptGenTemplate": (PromptGenTemplate, "PromptGen Template"),
    "PromptGenOllamaRewrite": (PromptGenOllamaRewrite, "PromptGen Ollama Rewrite"),
    "PromptGenShowText": (PromptGenShowText, "PromptGen Show / Save Text"),
    "PromptGenCounter": (PromptGenCounter, "PromptGen Counter"),
    "PromptGenRandomFloat": (PromptGenRandomFloat, "PromptGen Random Float"),
    "PromptGenBatchText": (PromptGenBatchText, "PromptGen Batch Text Loader"),
    "PromptGenBatchImage": (PromptGenBatchImage, "PromptGen Batch Image Loader"),
    "PromptGenRandomImage": (PromptGenRandomImage, "PromptGen Random Image Loader"),
    "PromptGenSaveSettings": (PromptGenSaveSettings, "PromptGen Save Settings"),
    "PromptGenLoadSettings": (PromptGenLoadSettings, "PromptGen Load Settings"),
    "PromptGenGetSetting": (PromptGenGetSetting, "PromptGen Get Setting"),
    "PromptGenBatchVideo": (PromptGenBatchVideo, "PromptGen Batch Video Loader"),
    "PromptGenVideoList": (PromptGenVideoList, "PromptGen Video List Loader"),
    "PromptGenJoinVideos": (PromptGenJoinVideos, "PromptGen Join Videos"),
    "PromptGenVR180": (PromptGenVR180, "PromptGen Depth to VR180 Stereo"),
    "PromptGenVR180Settings": (PromptGenVR180Settings, "PromptGen VR180 Advanced Settings"),
    "PromptGenVR180Stereo": (PromptGenVR180Stereo, "PromptGen Depth to VR180 Stereo (old, all settings)"),
    "PromptGenSaveVR180": (PromptGenSaveVR180, "PromptGen Save VR180 Video"),
    "PromptGenSaveVideoHQ": (PromptGenSaveVideoHQ, "PromptGen Save Video (High Quality)"),
    "PromptGenSaveVR180Image": (PromptGenSaveVR180Image, "PromptGen Save VR180 Image"),
    "PromptGenVR180ToFlat": (PromptGenVR180ToFlat, "PromptGen VR180 to Flat"),
    "PromptGenBatchVR180ToFlat": (PromptGenBatchVR180ToFlat, "PromptGen Batch VR180 Video to Flat"),
    "PromptGenPairedFilenames": (PromptGenPairedFilenames, "PromptGen Paired Filenames"),
    "PromptGenLoadTextFile": (PromptGenLoadTextFile, "PromptGen Load Text File"),
    "PromptGenLoadImageFile": (PromptGenLoadImageFile, "PromptGen Load Image File"),
    "PromptGenCropForVideo": (PromptGenCropForVideo, "PromptGen Crop for Video"),
    "PromptGenCompositeFrames": (PromptGenCompositeFrames, "PromptGen Composite Video Frames"),
    "PromptGenTrapeziumWarp": (PromptGenTrapeziumWarp, "PromptGen Trapezium Warp (fake perspective)"),
    "PromptGenColorKey": (PromptGenColorKey, "PromptGen Color Key (remove background colour)"),
    "PromptGenCompositeImage": (PromptGenCompositeImage, "PromptGen Composite Image"),
    "PromptGenRefineMask": (PromptGenRefineMask, "PromptGen Refine Mask (shrink + feather)"),
}

NODE_CLASS_MAPPINGS = {node_id: cls for node_id, (cls, _) in _NODES.items()}
NODE_DISPLAY_NAME_MAPPINGS = {node_id: name for node_id, (_, name) in _NODES.items()}
