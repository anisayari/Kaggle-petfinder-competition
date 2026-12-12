import csv
import difflib
import io
import json
import os
from math import sqrt
from os.path import join as jp
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from pandas import json_normalize
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
)

# Any results you write to the current directory are saved as output.
input_dir = jp(os.pardir, 'input')

train_data_path = "../input/petfinder-adoption-prediction/train/train.csv"
test_data_path = '../input/petfinder-adoption-prediction/test/test.csv'


def quadratic_weighted_kappa(y, predictions):
    # Supplying explicit labels to sklearn silently drops rows outside that set.
    return cohen_kappa_score(_classes(y), _classes(predictions), labels=range(5), weights="quadratic")


class OptimizedRounder:
    """Fit ordered decision thresholds only after generating out-of-fold predictions."""

    def fit(self, X, y):
        scores = np.asarray(X, dtype=float)
        labels = validate_labels(y)
        if scores.shape != labels.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite prediction per training label")

        order = np.argsort(scores)
        scores = scores[order]
        labels = labels[order].astype(float)
        # A threshold may only split distinct predictions. Each cut raises
        # the class of a suffix by one, changing its squared error by
        # (2 * old_class + 1) * count - 2 * sum(labels).
        boundaries = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1, len(scores)]
        counts = len(scores) - boundaries
        sums = labels.sum() - np.r_[0, labels.cumsum()][boundaries]
        steps = np.arange(1, 8, 2)[:, None]
        mean = labels.mean()
        base = labels @ labels

        self.coef_ = np.arange(0.5, 4)
        best = 1 - quadratic_weighted_kappa(labels, self.predict(scores))
        # QWK = 1 - observed / expected squared error. Minimize that ratio
        # with Dinkelbach updates. A constant classifier has ratio 1, so a
        # non-negative coefficient on each step keeps the optimal cuts ordered.
        ratio = 1.0
        while True:
            costs = (1 - ratio) * steps * counts - 2 * (sums - ratio * mean * counts)
            cuts = costs.argmin(axis=1)
            observed = base + (steps[:, 0] * counts[cuts] - 2 * sums[cuts]).sum()
            expected = base + ((steps[:, 0] - 2 * mean) * counts[cuts]).sum()
            candidate = observed / expected
            if candidate < best - 1e-12:
                self.coef_ = np.array([self._threshold(scores, k) for k in boundaries[cuts]])
                best = candidate
            if ratio - candidate <= 1e-12:
                break
            ratio = candidate
        return self

    @staticmethod
    def _threshold(scores, index):
        if index == 0:
            return scores[0]
        # A terminal cut must lie strictly above every observed prediction.
        # No finite float lies above float64's largest value.
        with np.errstate(under="ignore"):
            if index == len(scores):
                last = scores[-1]
                return np.inf if last == np.finfo(float).max else np.nextafter(last, np.inf)
            left, right = scores[index - 1:index + 1]
            midpoint = left / 2 + right / 2
            return midpoint if left < midpoint <= right else right

    def predict(self, X, coef=None):
        values = np.asarray(X, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Predictions must be finite")
        thresholds = self.coef_ if coef is None else np.asarray(coef, dtype=float)
        # Permit the upper sentinel only for the fitted cuts (or their copy).
        valid = np.isfinite(thresholds)
        if np.array_equal(thresholds, getattr(self, "coef_", None)):
            valid |= np.isposinf(thresholds)
        if thresholds.shape != (4,) or not valid.all():
            raise ValueError("Expected four finite thresholds")
        thresholds = np.sort(thresholds)
        return np.searchsorted(thresholds, values, side="right")

    def coefficients(self):
        return self.coef_.copy()


def _classes(values):
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.dtype.kind in "bc":
        raise ValueError("AdoptionSpeed labels must be integers from 0 to 4")
    labels = raw.astype(float)
    if not np.isin(labels, range(5)).all():
        raise ValueError("AdoptionSpeed labels must be integers from 0 to 4")
    return labels.astype(int)


def validate_labels(values):
    labels = _classes(values)
    if np.unique(labels).size < 2:
        raise ValueError("At least two adoption speeds are required to calculate kappa")
    return labels


def impact_coding(data, feature, target="y", n_folds=20):
    """Estimate each training row's category mean without that fold's targets."""
    splits = KFold(n_splits=min(n_folds, len(data)), shuffle=True, random_state=42)
    encoded = pd.Series(index=data.index, dtype=float)
    for train_idx, valid_idx in splits.split(data):
        fold = data.iloc[train_idx]
        mapping = fold.groupby(feature, observed=True)[target].mean()
        values = data.iloc[valid_idx][feature].map(mapping).astype(float)
        encoded.iloc[valid_idx] = values.fillna(fold[target].mean()).to_numpy()
    return encoded, data.groupby(feature, observed=True)[target].mean(), data[target].mean()


def frequency_encoding(df, col_name):
    new_name = "{}_counts".format(col_name)
    new_col_name = "{}_freq".format(col_name)
    grouped = df.groupby(col_name).size().reset_index(name=new_name)
    df = df.merge(grouped, how="left", on=col_name)
    df[new_col_name] = df[new_name] / df[new_name].count()
    del df[new_name]
    return df


def rmse(actual, predicted):
    return sqrt(mean_squared_error(actual, predicted))


def detect_language(description):
    import langid
    lang = langid.classify(description)[0]
    if lang in ['fi', 'lb', 'pl', 'nb', 'eo', 'et', 'pt', 'lt',
                'no', 'de', 'tl', 'nl', 'da', 'ro', 'fr', 'it',
                'hr', 'la', 'sw', 'es', 'mg', 'mt', 'sl', 'eu',
                'sv', 'ca', 'cs', 'sk', 'xh', 'hu']:
        lang = 'en'
    if lang in ['af', 'ms', 'jv', 'ja', 'bs']:
        lang = 'id'
    return lang


def reduce_mem_usage(df):
    """ iterate through all the columns of a dataframe and modify the data type
        to reduce memory usage.
    """
    start_mem = df.memory_usage().sum() / 1024 ** 2
    print('Memory usage of dataframe is {:.2f} MB'.format(start_mem))

    for col in df.columns:
        col_type = df[col].dtype

        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            df[col] = df[col].astype('category')

    end_mem = df.memory_usage().sum() / 1024 ** 2
    print('Memory usage after optimization is: {:.2f} MB'.format(end_mem))
    print('Decreased by {:.1f}%'.format(100 * (start_mem - end_mem) / start_mem))

    return df


# state GDP: https://en.wikipedia.org/wiki/List_of_Malaysian_states_by_GDP
state_gdp = {
    41336: 116.679,
    41325: 40.596,
    41367: 23.02,
    41401: 190.075,
    41415: 5.984,
    41324: 37.274,
    41332: 42.389,
    41335: 52.452,
    41330: 67.629,
    41380: 5.642,
    41327: 81.284,
    41345: 80.167,
    41342: 121.414,
    41326: 280.698,
    41361: 32.270
}

# state population: https://en.wikipedia.org/wiki/Malaysia
state_population = {
    41336: 33.48283,
    41325: 19.47651,
    41367: 15.39601,
    41401: 16.74621,
    41415: 0.86908,
    41324: 8.21110,
    41332: 10.21064,
    41335: 15.00817,
    41330: 23.52743,
    41380: 2.31541,
    41327: 15.61383,
    41345: 32.06742,
    41342: 24.71140,
    41326: 54.62141,
    41361: 10.35977
}

color_label = {
    0: 'empty',
    1: 'Black',
    2: 'Brown',
    3: 'Golden',
    4: 'Yellow',
    5: 'Cream',
    6: 'Gray',
    7: 'White'
}
state_label = {
41336:'Johor',
41325:'Kedah',
41367:'Kelantan',
41401:'Kuala Lumpur',
41415:'Labuan',
41324:'Melaka',
41332:'Negeri Sembilan',
41335:'Pahang',
41330:'Perak',
41380:'Perlis',
41327:'Pulau Pinang',
41345:'Sabah',
41342:'Sarawak',
41326:'Selangor',
41361:'Terengganu',
}
contact_mean = ['whatsapp', 'dm', 'pm', 'text', 'messenger', 'email', 'sms', 'phone', 'call']


def get_contacts_source(description):
    return


def extract_features(df):
    import cv2
    from tqdm import tqdm
    from tensorflow.keras.applications.densenet import preprocess_input, DenseNet121
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import GlobalAveragePooling2D, Input, Lambda, AveragePooling1D
    import tensorflow.keras.backend as K
    import tensorflow as tf
    from tensorflow.python.client import device_lib

    tf.logging.set_verbosity(tf.logging.INFO)
    sess = tf.Session()

    def get_available_gpus():
        local_device_protos = device_lib.list_local_devices()
        return [x.name for x in local_device_protos if x.device_type == 'GPU']

    print(get_available_gpus())

    def get_image_path(adoptionspeed):
        if np.isnan(adoptionspeed):
            return 'petfinder-adoption-prediction/test_images'
        else:
            return 'petfinder-adoption-prediction/train_images'

    def load_image(path, img_size):
        def resize_to_square(im, img_size):
            old_size = im.shape[:2]  # old_size is in (height, width) format
            ratio = float(img_size) / max(old_size)
            new_size = tuple([int(x * ratio) for x in old_size])
            # new_size should be in (width, height) format
            im = cv2.resize(im, (new_size[1], new_size[0]))
            delta_w = img_size - new_size[1]
            delta_h = img_size - new_size[0]
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_w - (delta_w // 2)
            color = [0, 0, 0]
            new_im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
            return new_im

        image = cv2.imread(path)
        new_image = resize_to_square(image, img_size)
        new_image = preprocess_input(new_image)
        return new_image

    def init_densenet():
        print('[INFO] Init Densenet...')
        inp = Input((256, 256, 3))
        print('[INFO] import Densenet')
        backbone = DenseNet121(input_tensor=inp, include_top=False,
                               weights='../input/densenet-121-weights/densenet121_weights_tf_dim_ordering_tf_kernels_notop.h5')
        print('[INFO] import Densenet DONE')
        x = backbone.output
        x = GlobalAveragePooling2D()(x)
        x = Lambda(lambda x: K.expand_dims(x, axis=-1))(x)
        x = AveragePooling1D(4)(x)
        out = Lambda(lambda x: x[:, :, 0])(x)
        m = Model(inp, out)
        print('[INFO] Init Densenet DONE.')
        return m

    m = init_densenet()

    print('[INFO] Start Image Features_Extraction...')
    extract_features_path = jp(input_dir, 'image_extraction_features.csv')
    if os.path.isfile(extract_features_path):
        print('[INFO] File in the system find OK')
        df_features = pd.read_csv(extract_features_path, sep=";")
        if df_features.shape[0] == df.shape[0] and df_features['PetID'].equals(df['PetID']):
            print('[INFO] File in the system with the same size and PetID OK')
            df = pd.concat([df.set_index('PetID'), df_features.set_index('PetID')], sort=False, axis=1).reset_index()
            df.rename(columns={df.columns[0]: "PetID"}, inplace=True)
            print('[INFO] Image Features_Extraction DONE.')
            return df
    print('[INFO] File saved does not match')
    img_size = 256
    batch_size = 16
    pet_ids = df['PetID'].values
    adoptionspeed_list = df['AdoptionSpeed'].values
    n_batches = len(pet_ids) // batch_size + 1
    features = {}
    for b in tqdm(range(n_batches)):
        start = b * batch_size
        end = (b + 1) * batch_size
        batch_pets = pet_ids[start:end]
        batch_images = np.zeros((len(batch_pets), img_size, img_size, 3))
        for i, (pet_id, adoptionspeed_) in enumerate(zip(batch_pets, adoptionspeed_list)):

            subfolder = get_image_path(adoptionspeed_)
            # _photos = int(df[df['PetID']==pet_id].PhotoAmt)
            # print(_photos)
            image_name = '{}-{}.jpg'.format(pet_id, 1)
            image_path = jp(input_dir, subfolder, image_name)
            if os.path.isfile(image_path):
                batch_images[i] = load_image(image_path, 256)
        batch_preds = m.predict(batch_images)
        for i, pet_id in enumerate(batch_pets):
            features[pet_id] = batch_preds[i]

    df_features = pd.DataFrame.from_dict(features, orient='index')
    df_features.rename(columns=lambda k: 'img_{}'.format(k), inplace=True)
    df_features.reset_index(inplace=True)
    df_features.rename(columns={df_features.columns[0]: "PetID"}, inplace=True)
    n_components = 200
    svd = TruncatedSVD(n_components=n_components)
    X = df_features[['img_{}'.format(k) for k in range(256)]].values
    svd.fit(X)
    print('fit done')
    X_svd = svd.transform(X)
    X_svd = pd.DataFrame(X_svd, columns=['img_svd_{}'.format(i) for i in range(n_components)])
    X_svd['PetID'] = df.PetID.values.tolist()



    df = pd.concat([df.set_index('PetID'), X_svd.set_index('PetID')], sort=False, axis=1).reset_index()
    df.rename(columns={df.columns[0]: "PetID"}, inplace=True)
    print('[INFO] Image Features_Extraction DONE.')
    return df


def features_engineering(dfs):
    from PIL import Image
    from tqdm import tqdm
    def get_sentiments(df, subfolder):
        sentiments = []
        pet_ids = df.PetID
        with tqdm(total=len(pet_ids), desc='Reading sentiment') as pbar:
            for pet_id in pet_ids:
                result = {'PetID': pet_id, 'sent_magnitude': 0.0, 'sent_score': 0.0, 'sent_number_of_sentence': 0,
                          'sent_number_of_entities': 0, 'entities': ' '}
                filepath = jp(input_dir, subfolder, '{}.json'.format(pet_id))
                if os.path.isfile(filepath):
                    with open(filepath, encoding="utf8") as f:
                        data = json.load(f)
                        result['entities'] = result['entities'].join([x['name'] for x in data['entities']])
                        result['sent_magnitude'] = data['documentSentiment']['magnitude']
                        result['sent_score'] = data['documentSentiment']['score']
                        result['sent_number_of_sentence'] = len(data['sentences'])
                        result['sent_number_of_entities'] = len(data['entities'])
                sentiments.append(result)
                pbar.update()
        df = pd.concat([df.set_index('PetID'), pd.DataFrame.from_dict(sentiments).set_index('PetID')],
                       sort=False, axis=1).reset_index()
        df.rename(columns={df.columns[0]: "PetID"}, inplace=True)
        return df

    def get_image_details(df, subfolder):
        from joblib import Parallel, delayed

        def myfun(idnex, row):
            _id = row.PetID
            if np.isnan(row.PhotoAmt):
                _photos = 0
            else:
                _photos = int(row.PhotoAmt)
            count = 0
            result = {'PetID': _id, 'width': 0, 'height': 0, 'resolution': 0, 'vector_mean': 0, 'vector_std': 0}
            for i in range(_photos):
                image_name = '{}-{}.jpg'.format(_id, str(i + 1))
                image_path = jp(input_dir, subfolder, image_name)
                if os.path.isfile(image_path):
                    image = Image.open(image_path)
                    size = image.size
                    vector = np.asarray(image)
                    result['vector_mean'] += np.mean(vector)
                    result['vector_std'] += np.std(vector)
                    result['width'] += size[0]
                    result['height'] += size[1]
                    count += 1
            if count > 0:
                result['width'] = result['width'] / _photos
                result['height'] = result['height'] / _photos
                result['vector_mean'] = result['vector_mean'] / _photos
                result['vector_std'] = result['vector_std'] / _photos
                result['resolution'] = result['width'] * result['height']
            return result

        with tqdm(total=len(df), desc='Reading Images') as pbar:
            image_details = Parallel(n_jobs=-1, verbose=-1, backend="threading")(
                delayed(myfun)(index, row) for index, row in df.iterrows())
            pbar.update()

        df = pd.concat([df.set_index('PetID'), pd.DataFrame(image_details).set_index('PetID')],
                       sort=False, axis=1).reset_index()
        df.rename(columns={df.columns[0]: "PetID"}, inplace=True)

        return df

    def get_metadata(df, subfolder):
        # color details extraction
        vertex_xs = []
        vertex_ys = []
        bounding_confidences = []
        bounding_importance_fracs = []
        dominant_blues = []
        dominant_greens = []
        dominant_reds = []
        dominant_pixel_fracs = []
        dominant_scores = []
        label_descriptions = []
        label_scores = []
        label_topicalities = []
        nf_count = 0
        nl_count = 0

        confidence_mean = []
        pixel_fraction_mean = []
        score_mean = []
        importance_mean = []

        print('[INFO] Getting metadata')
        for pet in tqdm(df.PetID):
            try:
                # Metadata
                metadata_path = jp(input_dir, subfolder, str(pet) + '-1.json')
                with open(metadata_path, 'r', errors='ignore') as f:
                    data = json.load(f)
                vertex_x = data['cropHintsAnnotation']['cropHints'][0]['boundingPoly']['vertices'][2]['x']
                vertex_xs.append(vertex_x)
                vertex_y = data['cropHintsAnnotation']['cropHints'][0]['boundingPoly']['vertices'][2]['y']
                vertex_ys.append(vertex_y)

                bounding_confidence = data['cropHintsAnnotation']['cropHints'][0]['confidence']
                bounding_confidences.append(bounding_confidence)

                dominant_pixel_frac = data['imagePropertiesAnnotation']['dominantColors']['colors'][0]['pixelFraction']
                dominant_pixel_fracs.append(dominant_pixel_frac)

                dominant_score = data['imagePropertiesAnnotation']['dominantColors']['colors'][0]['score']
                dominant_scores.append(dominant_score)

                file_colors = data['imagePropertiesAnnotation']['dominantColors']['colors']
                file_crops = data['cropHintsAnnotation']['cropHints']

                confidence_mean.append(np.asarray([x['score'] for x in file_colors]).mean())
                pixel_fraction_mean.append(np.asarray([x['pixelFraction'] for x in file_colors]).mean())
                score_mean.append(np.asarray([x['confidence'] for x in file_crops]).mean())
                if 'importanceFraction' in file_crops[0].keys():
                    importance_mean.append(np.asarray([x['importanceFraction'] for x in file_crops]).mean())
                else:
                    importance_mean.append(-1)

                bounding_importance_frac = data['cropHintsAnnotation']['cropHints'][0].get('importanceFraction', -1)
                bounding_importance_fracs.append(bounding_importance_frac)

                dominant_blue = data['imagePropertiesAnnotation']['dominantColors']['colors'][0]['color']['blue']
                dominant_blues.append(dominant_blue)
                dominant_green = data['imagePropertiesAnnotation']['dominantColors']['colors'][0]['color']['green']
                dominant_greens.append(dominant_green)
                dominant_red = data['imagePropertiesAnnotation']['dominantColors']['colors'][0]['color']['red']
                dominant_reds.append(dominant_red)

                if data.get('labelAnnotations'):
                    label_description_all_tmp = ' '.join([x['description'] for x in data['labelAnnotations']])

                    label_description = data['labelAnnotations'][0]['description']
                    label_descriptions.append(label_description)

                    label_score = data['labelAnnotations'][0]['score']
                    label_scores.append(label_score)

                    label_topicality = data['labelAnnotations'][0]['topicality']
                    label_topicalities.append(label_topicality)
                else:
                    nl_count += 1
                    label_scores.append(-1)
                    label_topicalities.append(-1)
                    label_descriptions.append('nothing')

            except FileNotFoundError:
                confidence_mean.append(-1)
                pixel_fraction_mean.append(-1)
                score_mean.append(-1)
                importance_mean.append(-1)

                nf_count += 1
                vertex_xs.append(-1)
                vertex_ys.append(-1)
                bounding_confidences.append(-1)
                bounding_importance_fracs.append(-1)
                dominant_blues.append(-1)
                dominant_greens.append(-1)
                dominant_reds.append(-1)
                dominant_pixel_fracs.append(-1)
                dominant_scores.append(-1)
                label_descriptions.append('nothing')
                label_scores.append(-1)
                label_topicalities.append(-1)

        df.loc[:, 'vertex_x'] = vertex_xs
        df.loc[:, 'vertex_y'] = vertex_ys
        df.loc[:, 'bounding_confidence'] = bounding_confidences
        df.loc[:, 'bounding_importance'] = bounding_importance_fracs
        df.loc[:, 'dominant_blue'] = dominant_blues
        df.loc[:, 'dominant_green'] = dominant_greens
        df.loc[:, 'dominant_red'] = dominant_reds
        df.loc[:, 'dominant_pixel_frac'] = dominant_pixel_fracs
        df.loc[:, 'dominant_score'] = dominant_scores
        df.loc[:, 'label_description'] = label_descriptions
        df.loc[:, 'label_score'] = label_scores
        df.loc[:, 'topicality'] = label_topicalities
        df.loc[:, 'confidence_mean'] = confidence_mean
        df.loc[:, 'pixel_fraction_mean'] = pixel_fraction_mean
        df.loc[:, 'score_mean'] = score_mean
        df.loc[:, 'importance_mean'] = importance_mean
        return df

    def get_rarity_of_a_breed_by_location(df):
        print('[INFO] Get Rarity')
        a = df.groupby(['Breed1', 'State'])['PetID'].count().reset_index()
        a.columns = ['Breed1', 'State', 'Breed1_name_COUNT_by_State']

        b = df.groupby(['State'])['PetID'].count().reset_index()
        b.columns = ['State', 'Pet_COUNT']

        c = a.merge(b, how="left", left_on="State", right_on='State')
        c['percentage_of_breed_in_the_state'] = c['Breed1_name_COUNT_by_State'] / c['Pet_COUNT'] * 100
        # c.drop('State',axis=1,inplace=True)
        df = df.merge(c, how='left', left_on=['Breed1', 'State'], right_on=['Breed1', 'State'])
        print('[INFO] Get Rarity DONE')
        return df

    breed_df = pd.read_csv('../input/petfinder-adoption-prediction/breed_labels.csv')
    mapping_breed = dict(breed_df[['BreedID', 'BreedName']].values)
    mapping_breed[0] = 'nothing'

    for i, (df_, kind) in enumerate(zip(dfs, ['train', 'test'])):
        df_['Breed1'] = df_.Breed1.fillna(0)
        df_['Breed2'] = df_.Breed2.fillna(0)
        df_['Breed1'] = np.where((df_['Breed1'] == 0) & (df_['Breed2'] != 0), df_['Breed2'], df_['Breed1'])
        df_['Breed2'] = np.where((df_['Breed2'] == df_['Breed1']), 0, df_['Breed2'])
        df_['Breed1_name'] = df_.Breed1.map(mapping_breed)
        df_['Breed2_name'] = df_.Breed2.map(mapping_breed)

        df_.PhotoAmt.fillna(0, inplace=True)
        df_ = get_metadata(df_, 'petfinder-adoption-prediction/' + kind + '_metadata')
        df_ = get_image_details(df_, 'petfinder-adoption-prediction/' + kind + '_images')
        df_ = get_sentiments(df_, 'petfinder-adoption-prediction/' + kind + '_sentiment')
        dfs[i] = df_
    df = pd.concat(dfs, ignore_index=True)
    del dfs,df_
    df['PureBreed'] = np.where((df['Breed2'] == 0), 1, 0)

    breed_df = pd.read_csv('../input/breed-details-augmented/breed_labels.csv',sep=';',header=0)
    mapping_breed = dict(breed_df[['BreedName','BreedID']].values)
    df['Breed1_augmented'] = df.Breed1_name.map(mapping_breed)
    df['Breed2_augmented'] = df.Breed2_name.map(mapping_breed)

    df['Color1'] = df.Color1.map(color_label)
    df['Color2'] = df.Color2.map(color_label)
    df['Color3'] = df.Color3.map(color_label)
    df = get_rarity_of_a_breed_by_location(df)

    df['In_Kuala_Lumpur'] = np.where(df['State'] == 41326, 1, 0)
    df["state_gdp"] = df.State.map(state_gdp)
    df["state_population"] = df.State.map(state_population)
    df['State'] = df.State.map(state_label)

    df['Breed2_augmented'] = df['Breed2_augmented'].fillna(0)
    df['Breed1_augmented'] = df['Breed1_augmented'].fillna(0)

    # Add breed details
    with open('../input/breed-details/rating.json', encoding="utf8") as f:
        data = json.load(f)
    def summarize_data(df):
        df = df.copy()
        df_cat = df[df['Adaptability'].isna()]
        df_cat.fillna(0,inplace=True)
        df_cat['Score'] =(df_cat["Affectionate with Family"]+df_cat["Amount of Shedding"]+
                               df_cat["Easy to Groom"]+ df_cat["General Health"]+df_cat["Intelligence"]+
                               df_cat["Kid Friendly"]+df_cat["Pet Friendly"]+df_cat["Potential for Playfulness"])/8.0

        df_dog= df[~df['Adaptability'].isna()]
        df_dog.fillna(0,inplace=True)
        df_dog['Score'] = (df_dog["Adaptability"]+df_dog["All Around Friendliness"]+
        df_dog["Exercise Needs"]+df_dog["Health Grooming"]+df_dog["Trainability"]+
                               df_dog["Adapts Well to Apartment Living"]+df_dog["Affectionate with Family"]+
        df_dog["Amount Of Shedding"]+df_dog["Dog Friendly"]+df_dog["Drooling Potential"]+
        df_dog["Easy To Groom"]+df_dog["Easy To Train"]+df_dog["Energy Level"]+
        df_dog["Friendly Toward Strangers"]+df_dog["General Health"]+df_dog["Good For Novice Owners"]+
        df_dog["Incredibly Kid Friendly Dogs"]+df_dog["Intelligence"]+df_dog["Intensity"]+
        df_dog["Potential For Mouthiness"]+df_dog["Potential For Playfulness"]+df_dog["Potential For Weight Gain"]+
        df_dog["Prey Drive"]+df_dog["Sensitivity Level"]+df_dog["Tendency To Bark Or Howl"]+df_dog["Tolerates Being Alone"]+\
                     df_dog["Tolerates Cold Weather"]+df_dog["Tolerates Hot Weather"])/27.0

        df["Size"].fillna(3,inplace=True)
        df_cat = pd.concat([df_cat, df_dog])
        df['Score'] = df_cat.Score
        df = df[['Score','Size']]
        return df

    keys = list(data.keys())
    df_breed_detail = pd.DataFrame()
    for i, key_ in enumerate(keys):
        df_tmp_key = json_normalize(data[key_])
        df_tmp_key['Breed_Name'] = key_
        df_tmp_key = df_tmp_key.set_index('Breed_Name')
        if i == 0:
            df_breed_detail = df_tmp_key
        else:
            df_breed_detail = pd.concat([df_breed_detail, df_tmp_key])
    del df_tmp_key

    df_breed_detail = summarize_data(df_breed_detail)
    map_breed = {}
    not_defined = list(set(df.Breed2_name.values.tolist() + df.Breed1_name.values.tolist()) - set(
        df_breed_detail.reset_index().Breed_Name.values.tolist()))
    for name_not_defined in not_defined:
        match = difflib.get_close_matches(name_not_defined, df_breed_detail.reset_index().Breed_Name.values.tolist())
        if len(match) > 0:
            match = match[0]
            map_breed[name_not_defined] = match
        else:
            type_ = df[df['Breed1_name'] == name_not_defined].Type.values.tolist()
            if len(type_) == 0:
                print('no match for', name_not_defined)
                continue
            type_ = type_[0]
            if type_ == 2:
                map_breed[name_not_defined] = 'Cat'
            else:
                map_breed[name_not_defined] = 'Dog'

    df_breed_detail.fillna(0, inplace=True)
    df_breed_detail.reset_index(inplace=True)


    df['Breed1_name_modified'] = df.Breed1_name.replace(map_breed)
    df['Breed2_name_modified'] = df.Breed2_name.replace(map_breed)

    df = pd.merge(df, df_breed_detail.add_prefix('Breed1_Name_'), how='left', left_on='Breed1_name_modified',
                  right_on='Breed1_Name_Breed_Name')
    df = pd.merge(df, df_breed_detail.add_prefix('Breed2_Name_'), how='left', left_on='Breed2_name_modified',
                  right_on='Breed2_Name_Breed_Name')
    df = df.drop('Breed2_Name_Breed_Name', axis=1)
    df = df.drop('Breed1_Name_Breed_Name', axis=1)

    df = df.drop('Breed1_name_modified', axis=1)
    df = df.drop('Breed2_name_modified', axis=1)

    for col_ in df.columns.tolist():
        if 'Breed1_Name_' in col_ or 'Breed2_Name_' in col_:
            df[col_].fillna(0, inplace=True)
    del df_breed_detail
    # Rescure count
    rescuer_count = df.groupby(['RescuerID'])['PetID'].count().reset_index()
    rescuer_count.rename(columns={rescuer_count.columns[0]: 'RescuerID'}, inplace=True)

    rescuer_count.columns = ['RescuerID', 'RescuerID_COUNT']
    df = df.merge(rescuer_count, how='left', on='RescuerID')
    df = df.drop('RescuerID', axis=1)

    Breed1_name_count = df.groupby(['Breed1_name'])['PetID'].count().reset_index()
    Breed1_name_count.rename(columns={Breed1_name_count.columns[0]: 'Breed1_name'}, inplace=True)
    Breed1_name_count.columns = ['Breed1_name', 'Breed1_name_COUNT']
    df = df.merge(Breed1_name_count, how='left', on='Breed1_name')

    Breed2_name_count = df.groupby(['Breed2_name'])['PetID'].count().reset_index()
    Breed2_name_count.rename(columns={Breed2_name_count.columns[0]: 'Breed2_name'}, inplace=True)
    Breed2_name_count.columns = ['Breed2_name', 'Breed2_name_COUNT']
    df = df.merge(Breed2_name_count, how='left', on='Breed2_name')

    df['log_count_breed1'] = (df['Breed1_name_COUNT'] + 1).apply(np.log)
    df['log_count_breed2'] = (df['Breed2_name_COUNT'] + 1).apply(np.log)

    # Description
    # TF-IDF
    df.Description.fillna('nothing', inplace=True)
    df['Description'] = df.Description.astype(str)
    df['DescLength'] = df.Description.apply(len)
    df['Lang'] = df.Description.apply(detect_language)

    df.Name.fillna('no name', inplace=True)
    # df['Name'] = df.Name.astype(str)
    df['Name'] = df['Name'].str.lower()
    df['IsNamed'] = (~df['Name'].isnull() | df['Name'].str.contains('no | none')).astype(int)
    df = df.drop('Name', axis=1)

    # Generate text features:
    print('[INFO] Generating text features')
    text_columns = ['Description', 'entities']
    for col_ in tqdm(text_columns):
        print(col_)
        text = df[col_].values.tolist()
        print('[INFO] Start count vectorize')
        cvec = CountVectorizer(min_df=5, ngram_range=(1, 3), max_features=1000,
                               strip_accents='unicode',
                               lowercase=True, analyzer='word', token_pattern=r'\w+',
                               stop_words='english')
        cvec.fit(text)
        X = cvec.transform(text)
        df['cvec_sum'] = X.sum(axis=1)
        df['cvec_mean'] = X.mean(axis=1)
        df['cvec_len'] = (X != 0).sum(axis=1)

        print('[INFO] Start TFDIDF')
        tfv = TfidfVectorizer(min_df=5, max_features=10000,
                              strip_accents='unicode', analyzer='word',
                              ngram_range=(1, 3), use_idf=1, smooth_idf=1, sublinear_tf=1,
                              stop_words='english')

        # Fit TFIDF
        X = tfv.fit_transform(text)
        df['tfidf_sum'] = X.sum(axis=1)
        df['tfidf_mean'] = X.mean(axis=1)
        df['tfidf_len'] = (X != 0).sum(axis=1)
        n_components = 120

        print('[INFO] Start NMF')
        nmf_ = NMF(n_components=n_components)
        X_nmf = nmf_.fit_transform(X)
        X_nmf = pd.DataFrame(X_nmf, columns=['{}_nmf_{}'.format(col_, i) for i in range(n_components)])
        X_nmf['PetID'] = df.PetID.values.tolist()
        df = pd.concat([df.set_index('PetID'), X_nmf.set_index('PetID')], sort=False, axis=1).reset_index()
        df.rename(columns={df.columns[0]: 'PetID'}, inplace=True)

        print('[INFO] Start SVD')
        svd = TruncatedSVD(n_components=n_components)
        svd.fit(X)
        print('fit done')
        X_svd = svd.transform(X)
        X_svd = pd.DataFrame(X_svd, columns=['{}_svd_{}'.format(col_, i) for i in range(n_components)])
        X_svd['PetID'] = df.PetID.values.tolist()
        df = pd.concat([df.set_index('PetID'), X_svd.set_index('PetID')], sort=False, axis=1).reset_index()
        df.rename(columns={df.columns[0]: 'PetID'}, inplace=True)

    for col_ in text_columns:
        df.drop(col_, axis=1, inplace=True)
    # ----------------------------------

    df['log_age'] = (df['Age'] + 1).apply(np.log)

    # Extend aggregates and improve column naming
    aggregates = ['mean', 'sum', 'var']
    columns_to_aggregate = [ 'bounding_confidence', 'bounding_importance', 'importance_mean',
                            'resolution', 'RescuerID_COUNT', 'Quantity','Age','Type']

    for col_ in columns_to_aggregate:
        if col_ != 'Breed1':
            df[col_] = df[col_].fillna(0)
            df[col_] = df[col_].astype(float)

    df['Type'] = np.where(df['Type']==1,'Dog','Cat')

    df_agg = df[columns_to_aggregate].groupby(['Age']).agg(aggregates)
    df_agg.columns = pd.Index(['{}_{}'.format(
        c[0], c[1].upper()) for c in df_agg.columns.tolist()])
    df_agg = df_agg.reset_index()
    df_agg = df_agg.fillna(0)

    df = pd.merge(df, df_agg.add_prefix('agg_'), how='left', left_on='Age', right_on='agg_Age')
    df['GrowthRate'] = df['Age'] / df['MaturitySize']
    df['WhetherVideo'] = (df['VideoAmt'] > 0).astype(int)

    df = pd.concat([df.drop('Lang', axis=1), pd.get_dummies(df['Lang'],prefix='Lang')], axis=1)
    df['isSenior'] = np.where(df['Age'] > 72, 1, 0)
    df['Number_of_media'] = df['PhotoAmt'] + 2*df['VideoAmt']

    df = extract_features(df)
    df = df.drop(['Breed1','Breed2','Age'],axis=1)
    reduce_mem_usage(df)
    return df


# MODELISATION
def _folds(target, groups, n_splits):
    if not isinstance(n_splits, (int, np.integer)) or n_splits < 2:
        raise ValueError("Validation requires at least two folds")
    if groups is None:
        count = min(n_splits, len(target))
        minimum = np.unique(target, return_counts=True)[1].min()
        strategy = StratifiedKFold if minimum >= count else KFold
        splitter = strategy(n_splits=count, random_state=42, shuffle=True)
        return list(splitter.split(target, target))
    count = min(n_splits, len(np.unique(groups)))
    if count < 2:
        raise ValueError("Validation requires at least two rescuers")
    if np.unique(target, return_counts=True)[1].min() >= count:
        splitter = StratifiedGroupKFold(n_splits=count, random_state=42, shuffle=True)
        folds = list(splitter.split(target, target, groups))
        if all(len(train) and len(valid) for train, valid in folds):
            return folds
    return list(GroupKFold(n_splits=count).split(target, target, groups))


def _stopping_split(size, groups):
    """Reserve rows or whole rescuers using membership alone, never their labels."""
    rows = np.arange(size)
    if groups is None:
        if size < 2:
            return None
        split = ShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        return next(split.split(rows))
    if len(groups) != size or pd.isna(groups).any():
        raise ValueError("Expected one rescuer per training row")
    if len(np.unique(groups)) < 2:
        return None
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    return next(split.split(rows, groups=groups))


def _estimates(values, index):
    size = len(index)
    if isinstance(values, (pd.Series, pd.DataFrame)) and not values.index.equals(index):
        if (len(values) != size or not index.is_unique or not values.index.is_unique
                or not index.isin(values.index).all()):
            raise ValueError("Prediction indices must match the requested rows")
        values = values.reindex(index)
    result = np.asarray(values, dtype=float)
    if result.shape not in ((size,), (size, 1)) or not np.isfinite(result).all():
        raise ValueError("Expected one finite estimate per row")
    return result.reshape(-1)


def run_cv_model(df_train, df_test, target, model_fn, params=None, eval_fn=None,
                 label="model", N_SPLITS=5, groups=None, *, report=True):
    """Produce one continuous prediction per held-out row and average test estimates."""
    for column in (target, groups):
        if isinstance(column, pd.Series) and not column.index.equals(df_train.index):
            raise ValueError("Training labels and groups must use the feature index")
    target = validate_labels(target)
    if len(target) != len(df_train):
        raise ValueError("Training labels must match the feature rows")
    folds = _folds(target, groups, N_SPLITS)
    pred_train = np.empty(len(df_train))
    pred_test = np.zeros(len(df_test))
    cv_scores, qwk_scores, importance = [], [], []
    for fold, (dev, valid) in enumerate(folds, start=1):
        options = {}
        if model_fn is runGB and groups is not None:
            options["training_groups"] = np.asarray(groups)[dev]
        estimates, predictions, weights = model_fn(
            df_train.iloc[dev], target[dev], df_train.iloc[valid], target[valid],
            df_test, dict(params or {}), label, **options)
        pred_train[valid] = _estimates(estimates, df_train.index[valid])
        pred_test += _estimates(predictions, df_test.index) / len(folds)
        if eval_fn is not None:
            cv_scores.append(eval_fn(target[valid], pred_train[valid]))
        # Never fit thresholds on the same labels used for a validation score.
        classes = np.digitize(pred_train[valid], [0.5, 1.5, 2.5, 3.5])
        if np.unique(np.r_[target[valid], classes]).size == 1:
            qwk_scores.append(np.nan)
        else:
            qwk_scores.append(quadratic_weighted_kappa(target[valid], classes))
        importance.append(pd.DataFrame({"feature": df_train.columns,
                                        "importance": weights, "fold": fold}))
    if report and cv_scores:
        print(f"{label} RMSE mean {np.mean(cv_scores):.5f}, std {np.std(cv_scores):.5f}")
    pooled = quadratic_weighted_kappa(target, np.digitize(pred_train, [0.5, 1.5, 2.5, 3.5]))
    if report:
        print(f"{label} pooled out-of-fold QWK {pooled:.5f}")
    return {"label": label, "train": pred_train, "test": pred_test, "cv": cv_scores,
            "qwk": qwk_scores, "pooled_qwk": pooled,
            "importance": pd.concat(importance, ignore_index=True)}


def fold_categories(train, valid, test):
    """Use only the training vocabulary. Unknown categories become missing."""
    columns = train.select_dtypes(include=["category", "string", "object"]).columns
    if not len(columns):
        return train, valid, test
    frames = [data.copy() for data in (train, valid, test)]
    for name in columns:
        vocabulary = pd.Categorical(train[name]).remove_unused_categories().categories
        for data in frames:
            data[name] = pd.Categorical(data[name], categories=vocabulary)
    return frames


def _training_rounds(train_X, train_y, training_groups, params, mode, rounds, early_stop, interval):
    """Keep the tuning model and its training-only vocabulary local to this step."""
    split = _stopping_split(len(train_X), training_groups) if early_stop else None
    if split is None:
        return rounds
    fit, stop = split
    inner_X, stop_X, _ = fold_categories(train_X.iloc[fit], train_X.iloc[stop], train_X.iloc[:0])
    if mode == "LGB":
        import lightgbm as lgb

        inner = lgb.Dataset(inner_X, label=train_y[fit])
        stopping = lgb.Dataset(stop_X, label=train_y[stop], reference=inner)
        selection = lgb.train(
            params, inner, num_boost_round=rounds, valid_sets=[stopping],
            callbacks=[lgb.log_evaluation(interval), lgb.early_stopping(early_stop, verbose=False)],
        )
        return selection.best_iteration or rounds

    import xgboost as xgb

    inner = xgb.DMatrix(inner_X, label=train_y[fit], enable_categorical=True)
    stopping = xgb.DMatrix(stop_X, label=train_y[stop], enable_categorical=True)
    selection = xgb.train(
        params, inner, num_boost_round=rounds, evals=[(stopping, "stopping")],
        early_stopping_rounds=early_stop, verbose_eval=interval,
    )
    return selection.best_iteration + 1


def runGB(train_X, train_y, test_X, test_y, test_X2, params, mode, *, training_groups=None):
    """Choose rounds on an inner split, then refit with every outer training row.

    The callback keeps test_y for compatibility. Neither booster uses it.
    """
    if mode not in ("LGB", "XGB"):
        raise ValueError(f"Unknown model: {mode}")
    params = dict(params)
    rounds = params.pop("num_rounds")
    interval = params.pop("verbose_eval")
    early_stop = params.pop("early_stop", None)
    train_y = np.asarray(train_y)
    rounds = _training_rounds(train_X, train_y, training_groups, params, mode, rounds, early_stop, interval)
    train_X, test_X, test_X2 = fold_categories(train_X, test_X, test_X2)
    if mode == "LGB":
        import lightgbm as lgb

        train = lgb.Dataset(train_X, label=train_y)
        model = lgb.train(params, train, num_boost_round=rounds)
        return model.predict(test_X), model.predict(test_X2), model.feature_importance()

    import xgboost as xgb

    train = xgb.DMatrix(train_X, label=train_y, enable_categorical=True)
    valid = xgb.DMatrix(test_X, enable_categorical=True)
    model = xgb.train(params, train, num_boost_round=rounds)
    weights = model.get_score()
    return (model.predict(valid),
            model.predict(xgb.DMatrix(test_X2, enable_categorical=True)),
            [weights.get(name, 0) for name in train_X.columns])


def _predict_cache(df_train, df_test, n_splits, *, report):
    target = validate_labels(df_train["AdoptionSpeed"])
    groups = df_train.get("RescuerID")
    train = df_train.drop(columns=["PetID", "AdoptionSpeed", "RescuerID"], errors="ignore")
    test = df_test[train.columns]

    lgb_params = {'application': 'regression',
              'boosting': 'gbdt',
              'metric': 'rmse',
              'num_leaves': 70,
              'max_depth': 10,
              'learning_rate': 0.012,
              'bagging_fraction': 0.65,
              'feature_fraction': 0.8,
              'min_split_gain': 0.02,
              # Keep the original cap on the full cache. A fixed minimum of
              # 100 makes every split impossible on small training folds.
              'min_child_samples': min(100, max(2, len(train) // 20)),
              'min_child_weight': 0.05,
              'lambda_l2': 0.0475,
              'verbosity': -1,
              'data_random_seed': 17,
              'early_stop': 800,
              'verbose_eval': 100 if report else 0,
              'num_rounds': 10000, }

    results = run_cv_model(train, test, target, runGB, lgb_params, rmse, "LGB", n_splits,
                           groups=groups, report=report)
    rounder = OptimizedRounder().fit(results["train"], target)
    if report:
        importance = results["importance"].groupby("feature")["importance"].mean()
        print(importance.sort_values(ascending=False).head(20))
        print("Out-of-fold RMSE", rmse(target, results["train"]))
        print("Submission thresholds", rounder.coefficients())
    predictions = rounder.predict(results["test"])
    return pd.DataFrame({"PetID": df_test["PetID"].to_numpy(), "AdoptionSpeed": predictions})


def calibrated_holdout(df_train, n_splits=5):
    """Reserve independent pets before choosing folds, tree counts or ordinal cuts."""
    split = _stopping_split(len(df_train), df_train.get("RescuerID"))
    if split is None:
        return None
    fit, valid = split
    training = df_train.iloc[fit]
    if (training.AdoptionSpeed.nunique() < 2
            or ("RescuerID" in training and training.RescuerID.nunique() < 2)):
        return None
    held_out = df_train.iloc[valid].drop(columns="AdoptionSpeed")
    prediction = _predict_cache(training, held_out, n_splits, report=False)
    return valid, prediction


def run_model(df_train, df_test, n_splits=5, *, evaluate=True):
    if evaluate:
        result = calibrated_holdout(df_train, n_splits)
        if result is None:
            print("Independent evaluation unavailable for these rescuer and class counts")
        else:
            valid, prediction = result
            actual = df_train.iloc[valid].AdoptionSpeed
            if actual.nunique() < 2:
                print("Independent QWK unavailable on a single-class holdout")
            else:
                score = quadratic_weighted_kappa(actual, prediction.AdoptionSpeed)
                print(f"Independent calibrated QWK {score:.5f} on {len(valid)} pets")
    return _predict_cache(df_train, df_test, n_splits, report=True)


def get_data_with_features_engineering():
    import matplotlib.pyplot as plt
    plt.rcParams['figure.figsize'] = (12, 9)
    plt.style.use('ggplot')

    debug = 0
    sample = 1000
    df_train = pd.read_csv(train_data_path)
    df_test = pd.read_csv(test_data_path)

    if debug:
        df_train = df_train.head(sample)
        df_test = df_test.head(sample)

    df = features_engineering([df_train, df_test])
    print(df.shape)
    return df

def _cache_lines(stream):
    # pandas' C parser silently truncates text at the first NUL byte.
    for number, line in enumerate(stream, start=1):
        if "\x00" in line:
            raise ValueError(f"NUL character in feature cache at line {number}")
        yield line


def read_cache(path):
    """Keep identifier text intact and split on explicitly empty targets only."""
    if not hasattr(path, "read"):
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            return read_cache(stream)
    if isinstance(path.read(0), bytes):
        path = io.StringIO(path.read().decode("utf-8-sig"), newline="")
    origin = path.tell()
    reader = csv.reader(_cache_lines(path), delimiter=";", strict=True)
    try:
        header = next(reader, [])
        if not header or len(header) != len(set(header)):
            raise ValueError("Expected unique feature cache columns")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Unexpected cache field count at line {reader.line_num}")
    except csv.Error as error:
        raise ValueError(f"Malformed feature cache at line {reader.line_num}") from error
    path.seek(origin)
    converters = dict.fromkeys(("PetID", "RescuerID", "AdoptionSpeed"), str)
    df = pd.read_csv(path, sep=";", converters=converters, skip_blank_lines=False)
    if (not {"AdoptionSpeed", "PetID"}.issubset(df) or not isinstance(df.index, pd.RangeIndex)
            or not set(df.columns).difference({"AdoptionSpeed", "PetID", "RescuerID"})):
        raise ValueError("Expected semicolon-separated PetID, AdoptionSpeed and feature columns")
    labelled = df.AdoptionSpeed.ne("")
    for column in ("PetID", "RescuerID"):
        if column in df:
            ids = df.loc[labelled, column] if column == "RescuerID" else df[column]
            if ids.isna().any() or ids.str.strip().eq("").any() or ids.str.strip().ne(ids).any():
                raise ValueError(f"Missing or malformed {column}")
    if df.PetID.duplicated().any():
        raise ValueError("PetID must be unique across training and test rows")
    if labelled.all() or not labelled.any():
        raise ValueError("Expected both labelled rows and unlabelled test rows")
    train = df.loc[labelled].copy()
    train["AdoptionSpeed"] = validate_labels(train.AdoptionSpeed)
    return train, df.loc[~labelled].copy()


def save_submission(path, frame, expected_ids):
    """Publish the complete submission only after all predictions pass validation."""
    if (frame.empty or list(frame.columns) != ["PetID", "AdoptionSpeed"]
            or frame.PetID.tolist() != list(expected_ids) or not frame.PetID.is_unique
            or not frame.AdoptionSpeed.isin(range(5)).all()):
        raise ValueError("Expected one valid adoption speed per test PetID, in order")
    frame = frame.assign(AdoptionSpeed=_classes(frame.AdoptionSpeed))
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            frame.to_csv(stream, index=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Predict PetFinder adoption speeds from cached features")
    parser.add_argument("--features", default="global.csv", help="Semicolon-separated feature table")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip the independent calibration check")
    args = parser.parse_args(argv)
    try:
        if (os.path.realpath(args.features) == os.path.realpath(args.output)
                or (os.path.exists(args.output) and os.path.samefile(args.features, args.output))):
            parser.error("Choose an output file distinct from the feature cache")
        train, test = read_cache(args.features)
        if "RescuerID" not in train:
            print("No RescuerID in cache. Validation uses row splits with stratification when feasible.")
        submission = run_model(train, test, evaluate=not args.skip_holdout)
        save_submission(args.output, submission, test.PetID)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
