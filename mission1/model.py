# Copyright (c) 2021 Shuai Wang (wsstriving@gmail.com)
#               2022 Zhengyang Chen (chenzhengyang117@gmail.com)
#               2023 Bing Han (hanbing97@sjtu.edu.cn)
#               2024 Zhengyang Chen (chenzhengyang117@gmail.com)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# WeSpeaker ResNet34/TSTP에서 사용하는 구성만 포함.
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio
from scipy.special import expit

class TSTP(nn.Module):

    def __init__(self, in_dim=0, **kwargs):
        super(TSTP, self).__init__()
        self.in_dim = in_dim

    def forward(self, x):
        # 마지막 차원이 시간 축이다.
        pooling_mean = x.mean(dim=-1)
        pooling_std = torch.sqrt(torch.var(x, dim=-1) + 1e-7)
        pooling_mean = pooling_mean.flatten(start_dim=1)
        pooling_std = pooling_std.flatten(start_dim=1)
        stats = torch.cat((pooling_mean, pooling_std), 1)
        return stats

    def get_out_dim(self):
        self.out_dim = self.in_dim * 2
        return self.out_dim

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes,
                               planes,
                               kernel_size=3,
                               stride=stride,
                               padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes,
                               planes,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes,
                          self.expansion * planes,
                          kernel_size=1,
                          stride=stride,
                          bias=False), nn.BatchNorm2d(self.expansion * planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(nn.Module):

    def __init__(self,
                 block,
                 num_blocks,
                 m_channels=32,
                 feat_dim=40,
                 embed_dim=128,
                 pooling_func='TSTP',
                 two_emb_layer=False):
        super(ResNet, self).__init__()
        self.in_planes = m_channels
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.stats_dim = int(feat_dim / 8) * m_channels * 8
        self.two_emb_layer = two_emb_layer

        self.conv1 = nn.Conv2d(1,
                               m_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(block,
                                       m_channels,
                                       num_blocks[0],
                                       stride=1)
        self.layer2 = self._make_layer(block,
                                       m_channels * 2,
                                       num_blocks[1],
                                       stride=2)
        self.layer3 = self._make_layer(block,
                                       m_channels * 4,
                                       num_blocks[2],
                                       stride=2)
        self.layer4 = self._make_layer(block,
                                       m_channels * 8,
                                       num_blocks[3],
                                       stride=2)

        self.pool = TSTP(in_dim=self.stats_dim * block.expansion)
        self.pool_out_dim = self.pool.get_out_dim()
        self.seg_1 = nn.Linear(self.pool_out_dim, embed_dim)
        if self.two_emb_layer:
            self.seg_bn_1 = nn.BatchNorm1d(embed_dim, affine=False)
            self.seg_2 = nn.Linear(embed_dim, embed_dim)
        else:
            self.seg_bn_1 = nn.Identity()
            self.seg_2 = nn.Identity()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _get_frame_level_feat(self, x):
        # 클래스 내부용
        x = x.permute(0, 2, 1)  # (B,T,F) => (B,F,T)

        x = x.unsqueeze_(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        return out

    def get_frame_level_feat(self, x):
        # 외부 호출용
        out = self._get_frame_level_feat(x)
        out = out.transpose(1, 3)
        out = torch.flatten(out, 2, -1)

        return out  # (B, T, D)

    def forward(self, x):
        out = self._get_frame_level_feat(x)

        stats = self.pool(out)

        embed_a = self.seg_1(stats)
        if self.two_emb_layer:
            out = F.relu(embed_a)
            out = self.seg_bn_1(out)
            embed_b = self.seg_2(out)
            return embed_a, embed_b
        else:
            return torch.tensor(0.0), embed_a

def ResNet34(feat_dim, embed_dim, pooling_func='TSTP', two_emb_layer=False):
    return ResNet(BasicBlock, [3, 4, 6, 3],
                  feat_dim=feat_dim,
                  embed_dim=embed_dim,
                  pooling_func=pooling_func,
                  two_emb_layer=two_emb_layer)

# 표준화는 학습 당시 float32 변환 순서를 유지한다.
def classifier_probability(embedding, checkpoint):
    values = np.asarray(embedding, dtype=np.float32).copy()
    values -= checkpoint['scaler_mean'].numpy()
    values /= checkpoint['scaler_scale'].numpy()
    logits = values @ checkpoint['lr_coef'].numpy().T + checkpoint['lr_intercept'].numpy()
    return expit(logits).reshape(-1)


def save_classifier(pipeline, checkpoint_path, training):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    scaler, lr = pipeline[0], pipeline[-1]
    checkpoint.update(scaler_mean=torch.from_numpy(scaler.mean_.copy()),
                      scaler_scale=torch.from_numpy(scaler.scale_.copy()),
                      lr_coef=torch.from_numpy(lr.coef_.copy()),
                      lr_intercept=torch.from_numpy(lr.intercept_.copy()),
                      classes=['M', 'F'], training=training)
    torch.save(checkpoint, checkpoint_path)


class GenderClassifier:
    def __init__(self, checkpoint_path, device):
        self.device = torch.device(device)
        self.checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        self.backbone = ResNet34(feat_dim=80, embed_dim=256)
        self.backbone.load_state_dict(self.checkpoint['backbone'], strict=True)
        self.backbone.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def embedding(self, audio, sample_rate):
        waveform = torch.from_numpy(audio)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
        waveform = waveform.unsqueeze(0).to(self.device)
        features = torchaudio.compliance.kaldi.fbank(
            waveform * 32768, num_mel_bins=80, frame_length=25, frame_shift=10,
            sample_frequency=16000, window_type='hamming', dither=0.0)
        features = features - features.mean(0)
        if len(features) < 16:
            raise ValueError('정제 음성이 너무 짧아 특징을 추출할 수 없습니다.')
        return self.backbone(features.unsqueeze(0))[-1][0].cpu().numpy()

    def predict(self, audio, sample_rate):
        vector = self.embedding(audio, sample_rate)
        probability = float(classifier_probability(vector, self.checkpoint)[0])
        return self.checkpoint['classes'][int(probability >= 0.5)]
