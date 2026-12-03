import sys

def xtts(text, ref, out):
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    tts.tts_to_file(
        text=text, file_path=out, speaker_wav=ref, language="ar",
        temperature=0.85, top_k=50, top_p=0.9, repetition_penalty=2.5,
        split_sentences=True,
    )

def f5(ref, ref_text, gen_text, out):
    import subprocess
    from huggingface_hub import hf_hub_download
    repo = "IbrahimSalah/Arabic-F5-TTS-v2"
    vocab = hf_hub_download(repo_id=repo, filename="vocab.txt")
    ckpt = hf_hub_download(repo_id=repo, filename="model_547500_8_18.pt")
    cfg = hf_hub_download(repo_id=repo, filename="F5TTS_Base_8_18.yaml")
    subprocess.run([
        sys.executable, "-m", "f5_tts.infer.infer_cli",
        "--model_cfg", cfg, "--model", "F5TTS_Base", "--ckpt_file", ckpt,
        "--vocab_file", vocab, "--ref_audio", ref, "--ref_text", ref_text,
        "--gen_text", gen_text, "--output_file", out,
        "--nfe_step", "32", "--cfg_strength", "1.8", "--speed", "0.9",
    ], check=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "xtts":
        xtts(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "f5":
        f5(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
