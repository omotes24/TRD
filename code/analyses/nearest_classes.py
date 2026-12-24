"""nearest_classes.py -- which training images are nearest to the OOD images that show ID classes (Appendix O, table of the six pairs on
which the reference distance lowers the AUROC).

  python analyses/nearest_classes.py --data DIR --out runs/reference --stl10-labels test_y.bin --imagenet-files files.txt   (CPU) -> classes.json

Reads the ten nearest bank images of every development image from own_edmc10.npz and own_in64.npz (relative_distance.py).  Share of neighbors that show
the class of the image: FGVC-Aircraft: airplanes; Oxford-IIIT Pets: cats and dogs; STL-10: the class of the image itself (its class monkey has no
counterpart in CIFAR-10 and is left out).  'base': the share of these classes in the bank.
Labels: cifar10_train_y.npy, cifar10_test_y.npy; the label file of the STL-10 archive; for ImageNet-64 a text file with one line per training image
(in the order of in64_imagenet_train10.npy) that names its file, whose folder is the synset."""
import os
import numpy as np
from common import CONFIG, arguments, dev_bank_indices, log, save, split_rows

a = arguments(__doc__, ('--stl10-labels', {}), ('--imagenet-files', {}), model=False); OUT = {}; load = lambda n: np.load(os.path.join(a.data, f'{n}.npy'), mmap_mode='r')
Z = np.load(os.path.join(a.out, 'own_edmc10.npz')); y = np.asarray(load('cifar10_train_y'))[dev_bank_indices(50000)]; rows = {r[0]: np.asarray(r[2], np.int64) for r in split_rows('val1', 'edmc10')}
STL = {1: 0, 2: 2, 3: 1, 4: 3, 5: 4, 6: 5, 7: 7, 9: 8, 10: 9}                                    # STL-10 label -> CIFAR-10 label (8, monkey: none)
s = np.fromfile(a.stl10_labels, dtype=np.uint8)[rows['sel-stl10_test']]; keep = np.array([int(v) in STL for v in s]); same = np.array([STL.get(int(v), -1) for v in s])[keep]; test = np.asarray(load('cifar10_test_y'))[rows['devall-cifar10_test']]
OUT['edmc10'] = {}
for g in 'fz':
    near = lambda n: y[Z[f'{n}|nn_{g}']]; animal = (3, 5)
    OUT['edmc10'][g] = dict(aircraft=dict(share=float((near('sel-aircraft_test') == 0).mean()), base=float((y == 0).mean())), pets=dict(share=float(np.isin(near('sel-pets_test'), animal).mean()), base=float(np.isin(y, animal).mean())),
                            stl10=dict(share=float((near('sel-stl10_test')[keep] == same[:, None]).mean()), base=float(np.mean([(y == c).mean() for c in same])), n=int(keep.sum())),
                            id_test=dict(share=float((near('devall-cifar10_test') == test[:, None]).mean()), base=0.1))
files = [l.strip().split('/')[-2] for l in open(a.imagenet_files)]; bank = dev_bank_indices(len(load(CONFIG['in64']['train']))); number = np.array([int(f[1:]) for f in np.array(files)[bank]]); Z = np.load(os.path.join(a.out, 'own_in64.npz'))
pets = ((number >= 2085620) & (number <= 2113978)) | np.isin(number, [2123045, 2123159, 2123394, 2123597, 2124075]); planes = np.isin(number, [2690373, 4552348])      # the synsets of dogs and cats; airliner, warplane
OUT['in64'] = {g: dict(aircraft=dict(share=float(planes[Z[f'sel-in64_aircraft_test|nn_{g}']].mean()), base=float(planes.mean())), pets=dict(share=float(pets[Z[f'sel-in64_pets_test|nn_{g}']].mean()), base=float(pets.mean()))) for g in 'fz'}
save(os.path.join(a.out, 'classes.json'), OUT); log(OUT)
