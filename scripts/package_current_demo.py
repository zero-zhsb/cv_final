"""Package a captioned demonstration of the complete frozen-feature method."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from package_final_demo import make_card

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'demo/examples/current'
METHOD = 'fusion448_672_joint_density_peak_2x2'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'anomaly_demo.zip').exists():
        parser.error('Choose a new output directory')
    cards = args.output / 'preview_cards'
    cards.mkdir(exist_ok=True)
    examples = []
    for name in ['pipe_fryum_006', 'pipe_fryum_063', 'cashew_074']:
        source = EXAMPLES / name
        prediction = json.loads((source / 'prediction.json').read_text(encoding='utf-8'))
        assert prediction['method'] == METHOD and prediction['shot'] == 8
        assert prediction['seed'] == 0 and prediction['calibration_count'] == 20
        assert len(prediction['reference_images']) == 8
        assert prediction['fit_details']['backbone_frozen']
        assert prediction['decision'] == ('NG' if prediction['score'] > prediction['threshold'] else 'OK')
        # Retain the actual image/heatmap/overlay; the card supplies a readable method name.
        image = Image.open(source / 'prediction.png').convert('RGB')
        image.crop((0, 34, image.width, image.height)).save(cards / (name + '.png'))
        examples.append((prediction, cards / (name + '.png')))
    assert [x[0]['decision'] for x in examples] == ['OK', 'NG', 'OK']
    normal, detected, missed = [x[0] for x in examples]
    score = lambda p: f"{p['decision']}  |  score {p['score']:.4f}  |  threshold {p['threshold']:.4f}"
    content = [
        (make_card('Inspect a product image',
                   'Recorded walkthrough of real CLI predictions; English captions, no narration.',
                   'FROZEN ViT-S/14', lines=(
                       'METHOD=fusion448_672_joint_density_peak_2x2',
                       'python scripts/inspect_product.py --method $METHOD',
                       '  --category pipe_fryum --shot 8 --seed 0',
                       '  --device cuda:0 --data-root "$VISA_1CLS"',
                       '  --image <product.jpg> --output <new-folder>')), 8),
        (make_card('Normal product: accepted',
                   'Pipe fryum 006 | The image score is below its normal-only threshold.',
                   score(normal), examples[0][1]), 9),
        (make_card('Defective product: flagged',
                   'Pipe fryum 063 | The local 2 x 2 score exceeds the calibrated threshold.',
                   score(detected), examples[1][1]), 10),
        (make_card('Remaining limitation: missed defect',
                   'Cashew 074 | A visible heatmap response does not ensure a defective image decision.',
                   score(missed), examples[2][1]), 10),
        (make_card('How the score is produced',
                   'The 20 calibration images are separate from the eight normal reference images.',
                   'NORMAL-ONLY FITTING', lines=(
                       '1. Frozen features at 448 and 672 pixels',
                       '2. Match patches; model local normal variation',
                       '3. Preserve peaks while sharing neighbor evidence',
                       '4. Image score = maximum 2 x 2 patch mean',
                       '5. OK / NG cutoff = normal-score 95th percentile')), 10),
        (make_card('Measured results and cost',
                   'Six VisA categories, three reference sets | Means; complete tables are in the report.',
                   '8-SHOT', lines=(
                       'AnomalyDINO 448 -> proposed method',
                       'Image AUROC: 96.62% -> 97.43%',
                       'Pixel AUROC: 98.21% -> 98.59%',
                       'Prediction: 180.6 -> 367.7 ms/image (A6000)',
                       'Some categories regress; small defects remain')), 10),
    ]
    entries = []
    for i, (card, duration) in enumerate(content):
        filename = f'card-{i:02}.png'
        card.save(cards / filename)
        entries.extend([f"file '{filename}'", f'duration {duration}'])
    entries.append(f"file '{filename}'")
    (cards / 'timeline.txt').write_text('\n'.join(entries)+'\n', encoding='utf-8')
    video = args.output.resolve() / 'anomaly_demo.mp4'
    duration = sum(x[1] for x in content)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                    '-f', 'concat', '-safe', '1', '-i', 'timeline.txt',
                    '-t', str(duration), '-vf', 'fps=30', '-pix_fmt', 'yuv420p',
                    '-c:v', 'libx264', '-crf', '19', '-movflags', '+faststart', str(video)],
                   cwd=cards, check=True)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                               '-show_format', '-of', 'json', str(video)], text=True))
    stream = next(s for s in probe['streams'] if s['codec_type'] == 'video')
    assert stream['width'] == 1920 and stream['height'] == 1080
    assert stream['codec_name'] == 'h264' and abs(float(probe['format']['duration'])-duration) < .1
    archive = args.output / 'anomaly_demo.zip'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as z:
        z.write(video, 'anomaly_demo.mp4')
        z.write(ROOT / 'demo/current_demo.md', 'README.md')
        for path in sorted(EXAMPLES.rglob('*')):
            if path.is_file():
                z.write(path, Path('representative_outputs') / path.relative_to(EXAMPLES))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('prediction.json')]) == 3
        assert not any(n.endswith(('.py', '.pt', '.pth')) for n in z.namelist())
    audit = {'method': METHOD, 'duration_seconds': duration, 'width': 1920, 'height': 1080,
             'codec': 'h264', 'captioned': True, 'audio_track': False,
             'cases': [{k: p[k] for k in ['image', 'category', 'score', 'threshold', 'decision']} for p,_ in examples],
             'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
             'archive_bytes': archive.stat().st_size, 'zip_integrity': 'passed'}
    (args.output / 'demo_verification.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
