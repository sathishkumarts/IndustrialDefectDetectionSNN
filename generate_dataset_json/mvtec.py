import os
import json
import argparse
import sys


class MVTecSolver(object):
    CLSNAMES = [
        'bottle', 'cable', 'capsule', 'carpet', 'grid',
        'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
        'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
    ]

    def __init__(self, root=None):
        # Default root: repo_root/data/mvtec (one level up from this script)
        if root is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            root = os.path.normpath(os.path.join(script_dir, '..', 'data', 'mvtec'))
        self.root = root
        self.meta_path = os.path.join(self.root, 'meta.json')

    def run(self):
        info = dict(train={}, test={})
        anomaly_samples = 0
        normal_samples = 0
        for cls_name in self.CLSNAMES:
            cls_dir = os.path.join(self.root, cls_name)
            if not os.path.isdir(cls_dir):
                print(f"Warning: class directory not found, skipping: {cls_dir}")
                continue
            for phase in ['train', 'test']:
                cls_info = []
                phase_dir = os.path.join(cls_dir, phase)
                if not os.path.isdir(phase_dir):
                    print(f"Warning: phase directory not found, skipping: {phase_dir}")
                    info[phase][cls_name] = cls_info
                    continue
                species = os.listdir(phase_dir)
                for specie in species:
                    is_abnormal = specie != 'good'
                    img_dir = os.path.join(phase_dir, specie)
                    if not os.path.isdir(img_dir):
                        print(f"Warning: expected image directory missing: {img_dir}")
                        continue
                    img_names = os.listdir(img_dir)
                    mask_dir = os.path.join(cls_dir, 'ground_truth', specie) if is_abnormal else None
                    mask_names = os.listdir(mask_dir) if (mask_dir and os.path.isdir(mask_dir)) else None
                    img_names.sort()
                    if mask_names is not None:
                        mask_names.sort()
                    for idx, img_name in enumerate(img_names):
                        mask_path = ''
                        if is_abnormal:
                            if mask_names is None or idx >= len(mask_names):
                                print(f"Warning: missing mask for {img_name} in {cls_name}/{specie}")
                            else:
                                mask_path = os.path.join(cls_name, 'ground_truth', specie, mask_names[idx])
                        info_img = dict(
                            img_path=os.path.join(cls_name, phase, specie, img_name).replace('\\', '/'),
                            mask_path=mask_path.replace('\\', '/') if mask_path else '',
                            cls_name=cls_name,
                            specie_name=specie,
                            anomaly=1 if is_abnormal else 0,
                        )
                        cls_info.append(info_img)
                        if phase == 'test':
                            if is_abnormal:
                                anomaly_samples += 1
                            else:
                                normal_samples += 1
                info[phase][cls_name] = cls_info
        with open(self.meta_path, 'w') as f:
            f.write(json.dumps(info, indent=4) + "\n")
        print('normal_samples', normal_samples, 'anomaly_samples', anomaly_samples)
def _parse_args():
    parser = argparse.ArgumentParser(description='Generate meta.json for MVTec dataset')
    parser.add_argument('--root', type=str, default=None,
                        help='Path to the mvtec dataset root. Defaults to repo_root/data/mvtec')
    return parser.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    runner = MVTecSolver(root=args.root)
    # Validate existence
    if not os.path.isdir(runner.root):
        print(f"ERROR: MVTec root not found: {runner.root}")
        print("Expected structure example:")
        print(os.path.join(runner.root, 'bottle', 'train'))
        print('\nPlace the MVTec dataset under that path, or run this script with --root PATH')
        sys.exit(2)
    runner.run()

