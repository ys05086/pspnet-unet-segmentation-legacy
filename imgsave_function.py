def read_label(label_path, data_path, size=256, mode='.jpg', prefix='Loading Data...', is_gt=False):
    f = open(label_path, 'r')
    lines = f.readlines()
    len_data = len(lines)
    imgs = np.zeros((len_data, size, size, 3), dtype=np.uint8)
    for it in tqdm(range(len_data), ncols=120, desc=prefix):
        name = lines[it].strip()
        img = cv2.imread(os.path.join(data_path, name + mode))

        img = cv2.resize(
            img,
            (size, size),
            interpolation=cv2.INTER_LINEAR if not is_gt else cv2.INTER_NEAREST
            )
        imgs[it, :, :, :] = img
    if is_gt:
        imgs = imgs[:, :, :, 0:1]
    return imgs

def read_label_list(label_path):
    f = open(label_path, 'r')
    lines = f.readlines()
    len_label = len(lines)
    labels = []
    for it in range(len_label):
        name = lines[it].strip()
        labels.append(name)
    return labels
