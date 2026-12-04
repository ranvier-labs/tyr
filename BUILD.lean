import Kiln.Rules
open Kiln.Rules

private def cppSharedLib (name outLib : String) (srcs : List String)
    (includeDirs : List String := ["cc/include", "cc/src"])
    (deps : List String := []) : TargetRule :=
  let incFlags := includeDirs.map fun d => s!"-I$(PKG_DIR)/{d}"
  let srcArgs := srcs.map fun s => s!"$(PKG_DIR)/{s}"
  let act : RuleAction := .run
    "CppSharedLib"
    "c++"
    (["-std=c++20", "-O3", "-fPIC", "-shared"] ++ incFlags ++ srcArgs ++ ["-o", s!"$(OUT_DIR)/{outLib}"])
    srcs
    [outLib]
  customRule name "cpp_shared_library" [act] srcs deps [("shared_lib", outLib), ("std", "c++20")]

private def tyrCoreRoots : Kiln.DepScan.ModuleRootMap :=
  [("Tyr", "Tyr")]

private def testRoots : Kiln.DepScan.ModuleRootMap :=
  [("Tests", "Tests"), ("Tyr", "Tyr")]

private def toolRoots : Kiln.DepScan.ModuleRootMap :=
  [("Tools", "Tools"), ("Tyr", "Tyr")]

private def exampleRoots : Kiln.DepScan.ModuleRootMap :=
  [("Examples", "Examples"), ("Tyr", "Tyr")]

private def testSpecs : List (String × String) := [
  ("test_runner",                "Tests.RunTests"),
  ("RunDistributedValues",       "Tests.RunDistributedValues"),
  ("RunRiemannianNanoGPTTests",  "Tests.RunRiemannianNanoGPTTests"),
  ("TestDiffusion",              "Tests.RunTestDiffusion"),
  ("TestDataLoader",             "Tests.RunTestDataLoader"),
  ("LagunaNvFp4Test",            "Tests.RunLagunaNvFp4"),
  ("LagunaMoeTest",              "Tests.RunLagunaMoe"),
  ("LagunaModelTest",            "Tests.RunLagunaModel"),
  ("LagunaFusedTest",            "Tests.RunLagunaFused"),
  ("LagunaRopeTest",             "Tests.RunLagunaRope"),
  ("test_typed_models",          "Tests.RunTypedModels")
]

private def toolSpecs : List (String × String × List String) := [
  ("CheckLayers",                 "Tools.CheckLayers",                 [":tools"]),
  ("GenerateSafeTensorsRecord",   "Tools.GenerateSafeTensorsRecord",   [":tools"]),
  ("GenerateUnicodeTables",       "Tools.GenerateUnicodeTables",       [":tools"]),
  ("GenerateFfiHeader",           "Tools.GenerateFfiHeader",           [":tyr-ffi"])
]

private def exampleSpecs : List (String × String) := [
  ("TrainGPT",                    "Examples.TrainGPT"),
  ("RunRiemannianNanoGPT",        "Examples.GPT.RunRiemannianNanoGPT"),
  ("TrainDiffusion",              "Examples.TrainDiffusion"),
  ("TrainNanoChat",               "Examples.NanoChat.TrainNanoChat"),
  ("NanoChatPipeline",            "Examples.NanoChat.Pipeline"),
  ("NanoChatChat",                "Examples.NanoChat.RunChat"),
  ("Qwen3ASRLiveMic",             "Examples.Qwen3ASR.LiveMic"),
  ("Qwen3ASRLiveMicTrueStream",   "Examples.Qwen3ASR.LiveMicTrueStream"),
  ("LagunaRunHF",                 "Examples.Laguna.RunHF"),
  ("FluxDemo",                    "Examples.Flux.FluxDemo"),
  ("Qwen3TTSEndToEnd",            "Examples.Qwen3TTS.EndToEnd"),
  ("KittenTTSPretrained",         "Examples.KittenTTSPretrained"),
  ("Qwen3ASRTranscribe",          "Examples.Qwen3ASR.Transcribe"),
  ("WhisperTranscribe",           "Examples.Whisper.Transcribe"),
  ("WhisperVoiceMode",            "Examples.Whisper.VoiceMode"),
  ("WhisperTranscribeInMem",      "Examples.Whisper.TranscribeInMem"),
  ("Qwen35RunHF",                 "Examples.Qwen35.RunHF"),
  ("Qwen25OmniRunHF",             "Examples.Qwen25Omni.RunHF"),
  ("Gemma4RunHF",                 "Examples.Gemma4.RunHF")
]

private def paritySpecs : List (String × String) := [
  ("ParityQwen3",                 "Examples.Parity.Qwen3"),
  ("ParityQwen35",                "Examples.Parity.Qwen35"),
  ("ParityQwen25Omni",            "Examples.Parity.Qwen25Omni"),
  ("ParityGemma4",                "Examples.Parity.Gemma4"),
  ("ParityWhisper",               "Examples.Parity.Whisper"),
  ("ParityLaguna",                "Examples.Parity.Laguna"),
  ("ParityQwen3ASR",              "Examples.Parity.Qwen3ASR"),
  ("ParityQwen3ASRAligner",       "Examples.Parity.Qwen3ASRAligner"),
  ("ParitySileroVAD",             "Examples.Parity.SileroVAD"),
  ("ParityQwen3TTSEncode",        "Examples.Parity.Qwen3TTSEncode"),
  ("ParityQwen3TTSSpeaker",       "Examples.Parity.Qwen3TTSSpeaker"),
  ("ParityQwen3TTSDecode",        "Examples.Parity.Qwen3TTSDecode"),
  ("ParityQwen3TTSTalker",        "Examples.Parity.Qwen3TTSTalker"),
  ("ParityKittenTTS",             "Examples.Parity.KittenTTS"),
  ("ParityFluxText",              "Examples.Parity.FluxText"),
  ("ParityFluxStep",              "Examples.Parity.FluxStep"),
  ("ParityFluxSample",            "Examples.Parity.FluxSample"),
  ("ParityTokenizer",             "Examples.Parity.Tokenizer"),
  ("ParityQwen35VL",              "Examples.Parity.Qwen35VL"),
  ("ParityGemma4VL",              "Examples.Parity.Gemma4VL")
]

def package : PackageDef := {
  pkgPath := "//"
  targets :=
    [ leanLibrary "tyr-ffi" [("Tyr.Core.FFI", "Tyr/Core/FFI")],
      cppSharedLib "libtyr" "cc/build/libTyrC.so"
        [ "cc/src/tyr.cpp",
          "cc/src/tyr_distributed.cpp",
          "cc/src/tyr_gated_delta.cpp",
          "cc/src/tyr_media_stub.cpp",
          "cc/src/tyr_parquet.cpp",
          "cc/src/tyr_polar.cpp" ]
        ["cc/include", "cc/src"]
        [":GenerateFfiHeader"],
      cudaBinary "tyr-laguna-moe-cuda" ["cc/src/tyr_laguna_moe.cu"] "sm_90" 1 ["cc/include", "cc/src"],
      leanLibrary "tyr" tyrCoreRoots [":libtyr", ":tyr-ffi"],
      leanLibrary "tools" [("Tools", "Tools")] [":tyr"],
      leanLibrary "tests" [("Tests", "Tests")] [":tyr", "//LeanTest:LeanTest"],
      leanLibrary "examples" [("Examples", "Examples")] [":tyr"],
      leanBinary "ffi_crash_probe" "Tests.FfiCrashProbe" testRoots [":tests"]
    ]
    ++ (toolSpecs.map fun (n, m, ds) => leanBinary n m toolRoots ds)
    ++ (testSpecs.map fun (n, m) => leanTest n m testRoots [":tests", "//LeanTest:LeanTest"])
    ++ (exampleSpecs.map fun (n, m) => leanBinary n m exampleRoots [":examples"])
    ++ (paritySpecs.map fun (n, m) => leanBinary n m exampleRoots [":examples"])
}
