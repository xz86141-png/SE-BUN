import argparse

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--gpu_id', type=int, default=0,
                        help='the number of gpu')
    parser.add_argument('--seed', type=int, default=100, help='seed')
    parser.add_argument('--no_pseudo', action='store_true',
                        help='prohibit to use pseudo labeling')
    # Learning setting
    parser.add_argument('--warmup', type=int, default=0,
                        help='warmup for double balancing')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='weight decay')
    parser.add_argument('--epochs',type=int, default=5000,
                        help='training epochs')
    parser.add_argument('--patience', type=int, default=2000,
                        help='patience for training')
    # Dataset
    parser.add_argument('--dataset', type=str, default='Cora',
                        help='Dataset Name')
    parser.add_argument('--imb_ratio', type=float, default=10,
                        help='Imbalance Ratio')
    parser.add_argument('--label_per_class', type=int, default=20,
                        help='the number of labels per class') # set imb_ratio to 1
    parser.add_argument('--no_feat_norm', action='store_true')
    parser.add_argument('--lamda', type=float, default=1)
    # Architecture
    parser.add_argument('--net', type=str, default='GCN',
                        help='Architecture name')
    parser.add_argument('--n_layer', type=int, default=2,
                        help='the number of layers')
    parser.add_argument('--feat_dim', type=int, default=256,
                        help='Feature dimension')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='dropout rate')
    parser.add_argument('--beta', type=float, default=0)
    parser.add_argument('--boundary', action='store_true',
                        help='use boundary')
    # Imbalance Loss
    parser.add_argument('--loss_type', type=str, default='ce',
                        help='Loss type', choices=['ce', 'rw', 'bs', 'rn'])
    args = parser.parse_args()

    return args