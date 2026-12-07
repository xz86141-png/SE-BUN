from utils import *
from data_utils import *
from nets import *
from losses import *
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch_geometric.utils as pygutils
import torch.nn.functional as F
import warnings
import torch
import numpy as np

warnings.filterwarnings("ignore")

class Trainer():
    def __init__(self, args, data, device):

        self.data = data.to(device)
        self.dataset = args.dataset
        self.args = args
        self.num_features = data.x.shape[1]
        self.num_nodes = data.x.shape[0]
        self.num_cls = data.y.max().item() + 1
        self.num_edges = data.edge_index.shape[1]
        self.seed = args.seed
        self.device = device
        self.prev_out = None
        ## Criterion Selection ##
        if args.loss_type in ['ce', 'rw']:
            self.criterion = CrossEntropy()
        elif args.loss_type == 'bs':
            self.criterion = BalancedSoftmax()
        elif args.loss_type == 'rn':
            self.criterion = ReNode(args, device)
        else:
            raise NotImplementedError("Not Implemented Loss!")
        
        self.criterion_u = RobustBalancedSoftmax(self.num_cls, self.args.beta)

    def init_model(self):
        if self.args.net == 'GCN':
            model = create_gcn(nfeat=self.num_features, nhid=self.args.feat_dim,
                            nclass=self.num_cls, dropout=self.args.dropout, nlayer=self.args.n_layer)
        elif self.args.net == 'GAT':
            model = create_gat(nfeat=self.num_features, nhid=self.args.feat_dim,
                            nclass=self.num_cls, dropout=self.args.dropout, nlayer=self.args.n_layer)
        elif self.args.net == "SAGE":
            model = create_sage(nfeat=self.num_features, nhid=self.args.feat_dim,
                            nclass=self.num_cls, dropout=self.args.dropout, nlayer=self.args.n_layer)
        else:
            raise NotImplementedError("Not Implemented Architecture!")
        
        optimizer = torch.optim.Adam([
            dict(params=model.reg_params, weight_decay=self.args.weight_decay),
            dict(params=model.non_reg_params, weight_decay=0),], lr=self.args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                            factor = 0.5,
                                                            patience = 100,
                                                           verbose=False)
        
        return model, optimizer, scheduler

    def boundary_minority_sampling(self, epoch, y, data_train_mask, x, edge_index):
        model = self.model
        criterion = self.criterion
        device = x.device
        num_nodes = x.shape[0]
        row, col = edge_index

        class_counts = torch.tensor(self.class_num_list, dtype=torch.float32, device=device)
        mean_count = class_counts.mean()
        minority_classes = (class_counts < mean_count).nonzero().view(-1)

        train_nodes = data_train_mask.nonzero().view(-1)

        if self.prev_out is None:
            with torch.no_grad():
                logits = model(x, edge_index)
                self.prev_out = logits.detach()

        with torch.no_grad():
            probs = F.softmax(self.prev_out[train_nodes], dim=1)
            train_y = y[train_nodes]
            conf_true = probs[torch.arange(len(train_nodes)), train_y]

            probs_clone = probs.clone()
            probs_clone[torch.arange(len(train_nodes)), train_y] = -1.0
            conf_other = probs_clone.max(dim=1)[0]

            margins = conf_true - conf_other
            minority_mask_in_train = torch.isin(train_y, minority_classes)
            minority_train_indices = train_nodes[minority_mask_in_train]
            minority_margins = margins[minority_mask_in_train]

            if len(minority_train_indices) > 0:
                k = max(1, int(len(minority_train_indices) * 0.3))
                _, hard_idx = torch.topk(minority_margins, k, largest=False)
                selected_boundary_nodes = minority_train_indices[hard_idx]
            else:
                selected_boundary_nodes = []

        degree = scatter_add(torch.ones_like(col), col, dim_size=num_nodes)
        train_degree = degree[data_train_mask]
        degree_dist = scatter_add(torch.ones_like(train_degree), train_degree).to(device).type(torch.float32)

        new_x_list, new_y_list, new_edges_src, new_edges_dst = [], [], [], []

        with torch.no_grad():
            for u in selected_boundary_nodes:
                u_label = y[u]
                neighbors = col[row == u]
                if len(neighbors) == 0: continue

                unlabeled_neighbors = neighbors[self.data_unlabel_mask[neighbors]]
                if len(unlabeled_neighbors) == 0: continue

                u_feat = x[u].unsqueeze(0)
                unlabeled_feats = x[unlabeled_neighbors]
                sim_to_u = F.cosine_similarity(unlabeled_feats, u_feat)

                best_idx_relative = torch.argmax(sim_to_u)
                best_unlabeled_node = unlabeled_neighbors[best_idx_relative]

                new_node_feat = x[best_unlabeled_node].clone()
                new_node_id = num_nodes + len(new_x_list)
                new_x_list.append(new_node_feat)
                new_y_list.append(u_label)

                prob_dist = degree_dist.unsqueeze(dim=0)
                aug_degree = torch.multinomial(prob_dist, 1).item()
                sampled_degree = min(max(aug_degree, 1), len(neighbors))

                neighbor_feats = x[neighbors]
                sim_to_neighbors = F.cosine_similarity(neighbor_feats, new_node_feat.unsqueeze(0))
                _, topk_idx = torch.topk(sim_to_neighbors, min(sampled_degree, len(neighbors)))
                selected_neighbors = neighbors[topk_idx]

                for v in selected_neighbors:
                    new_edges_src.extend([new_node_id, v.item()])
                    new_edges_dst.extend([v.item(), new_node_id])

        if len(new_x_list) > 0:
            new_x_tensor = torch.stack(new_x_list, dim=0)
            new_x = torch.cat([x, new_x_tensor], dim=0)
            new_x.requires_grad = True

            new_y_tensor = torch.stack(new_y_list, dim=0)
            new_y = torch.cat([y[data_train_mask], new_y_tensor], dim=0)

            new_edge_index_tensor = torch.tensor([new_edges_src, new_edges_dst], dtype=torch.long, device=device)
            new_edge_index = torch.cat([edge_index, new_edge_index_tensor], dim=1)

            new_train_mask = torch.cat([data_train_mask, torch.ones(len(new_x_list), dtype=torch.bool, device=device)],
                                       dim=0)
        else:
            new_x, new_edge_index, new_y, new_train_mask = x, edge_index, y[data_train_mask], data_train_mask

        output = model(new_x, new_edge_index)
        self.prev_out = output[:num_nodes].detach()
        loss = criterion(output[new_train_mask], new_y)
        return loss, output[:num_nodes]


    def init_data_imb(self):
        data_train_mask = self.data_train_mask
        stats = self.data.y[data_train_mask]
        n_data = []
        for i in range(self.num_cls):
            data_num = (stats == i).sum()
            n_data.append(int(data_num.item()))
        idx_info = get_idx_info(self.data.y, self.num_cls, data_train_mask)
        class_num_list = n_data

        imb_class_num = self.num_cls // 2
        new_class_num_list = []
        max_num = np.max(class_num_list[:self.num_cls-imb_class_num])
        for i in range(self.num_cls):
            if self.args.imb_ratio > 1 and i > self.num_cls-1-imb_class_num: #only imbalance the last classes
                new_class_num_list.append(min(int(max_num*(1./self.args.imb_ratio)), class_num_list[i]))
            elif self.args.imb_ratio > 1:
                new_class_num_list.append(class_num_list[i])
            else:
                new_class_num_list.append(self.args.label_per_class)
        class_num_list = new_class_num_list

        if self.args.imb_ratio >= 1:
            self.data_train_mask, self.idx_info = split_semi_dataset(len(self.data.x), n_data, self.num_cls, class_num_list, idx_info, self.device)
        # self.data_unlabel_mask = ~(self.data_train_mask | self.data_val_mask | self.data_test_mask)
        self.data_unlabel_mask = ~self.data_train_mask

        min_number = np.min(class_num_list)
        self.class_weight_list = np.array([float(min_number)/float(num) for num in class_num_list]) * self.args.imb_ratio
        self.class_num_list = torch.tensor(class_num_list)
        self.class_num_list_u = torch.zeros_like(self.class_num_list)
        if self.args.loss_type == 'rw':
            class_weight = get_weight(class_num_list).to(self.device)
            self.criterion.class_weight = class_weight
        elif self.args.loss_type == 'rn':
            self.criterion.calculate(self.data.y, self.data.edge_index, self.idx_info, self.data_train_mask)

    def init_random(self, train_ratio=0.1, val_ratio=0.4):
        y_len = self.data.y.size(0)
        indices = torch.randperm(y_len)

        train_index = indices[:int(y_len * train_ratio)]
        val_index = indices[int(y_len * train_ratio):int(y_len * (train_ratio + val_ratio))]
        test_index = indices[int(y_len * (train_ratio + val_ratio)):]

        self.data_train_mask = pygutils.index_to_mask(train_index, size=self.num_nodes).to(self.device)
        self.data_val_mask = pygutils.index_to_mask(val_index, size=self.num_nodes).to(self.device)
        self.data_test_mask = pygutils.index_to_mask(test_index, size=self.num_nodes).to(self.device)
        self.data_unlabel_mask = ~self.data_train_mask

        self.idx_info = get_idx_info(self.data.y, self.num_cls, self.data_train_mask)
        self.class_num_list = torch.tensor([(self.data.y[self.data_train_mask] == i).sum().item() for i in range(self.num_cls)])

    def init_data_few(self, val_per_class=30):
        indices = []
        y = self.data.y
        
        for i in range(self.num_cls):
            index = (y == i).nonzero().view(-1)
            index = index[torch.randperm(index.size(0))]
            indices.append(index)

        train_index = torch.cat([i[:self.args.label_per_class] for i in indices], dim=0)
        val_index = torch.cat([i[self.args.label_per_class:self.args.label_per_class+val_per_class] for i in indices], dim=0)
        test_index = torch.cat([i[self.args.label_per_class+val_per_class:] for i in indices], dim=0)

        self.data_train_mask = pygutils.index_to_mask(train_index, size=self.num_nodes)
        self.data_val_mask = pygutils.index_to_mask(val_index, size=self.num_nodes)
        self.data_test_mask = pygutils.index_to_mask(test_index, size=self.num_nodes)
        self.data_unlabel_mask = ~self.data_train_mask

        self.class_num_list = torch.tensor([self.args.label_per_class for _ in range(self.num_cls)])

    def test_epoch(self):
        model = self.model
        y = self.data.y
        if self.args.net == 'Diff':
            x = self.x_prop
        else:
            x = self.data.x
        edge_index = self.data.edge_index
        
        with torch.no_grad():
            model.eval()
            logits = model(x, edge_index)

        accs, baccs, f1s = [], [], []
        for _, mask in enumerate([self.data_train_mask, self.data_val_mask, self.data_test_mask]):
            pred = logits[mask].max(1)[1]
            y_pred = pred.cpu().numpy()
            y_true = y[mask].cpu().numpy()
            acc = pred.eq(y[mask]).sum().item() / mask.sum().item()
            bacc = balanced_accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='macro')

            accs.append(acc)
            baccs.append(bacc)
            f1s.append(f1)
        
        return accs, baccs, f1s
    
    def get_pred_label(self):
        model = self.model
        if self.args.net == 'Diff':
            x = self.x_prop
        else:
            x = self.data.x
        edge_index = self.data.edge_index

        with torch.no_grad():
            model.eval()
            logits = model(x, edge_index)

        confidence, self.pred_label = get_confidence(logits, with_softmax=False)
        self.pred_label[self.data_train_mask] = self.data.y[self.data_train_mask]
        threshold = confidence[self.data_unlabel_mask].mean().item()
        self.pseudo_mask = confidence.ge(threshold) & self.data_unlabel_mask

        self.utilize_list.append(self.pseudo_mask.sum().item() / self.data_unlabel_mask.sum().item())
        if self.pseudo_mask.sum().item() == 0:
            self.pseudo_acc.append(0)
        else:
            self.pseudo_acc.append((self.pred_label[self.pseudo_mask] == self.data.y[self.pseudo_mask]).sum().item() / self.pseudo_mask.sum().item())

    def get_prop_feature(self):
        edge_index = self.data.edge_index
        x = self.data.x

        adj = edge_index_to_sparse_mx(edge_index.cpu(), self.num_nodes)
        adj = process_adj(adj)
        x_prop = feature_propagation(adj, x, self.args.T, self.args.alpha)
        self.x_prop = x_prop.to(self.device)

    # For GraphENS
    def backward_hook(self, module, grad_input, grad_output):
        self.saliency = grad_input[0].data

    def train_epoch(self, epoch):
        model = self.model
        optimizer = self.optimizer
        y = self.data.y
        criterion = self.criterion
        criterion_u = self.criterion_u
        data_train_mask = self.data_train_mask
        x = self.data.x
        edge_index = self.data.edge_index
        loss = 0

        model.train()
        optimizer.zero_grad()
        if hasattr(self.args, 'boundary') and self.args.boundary:
            if epoch > self.args.warmup and not self.args.no_pseudo:
                loss_l, output = self.boundary_minority_sampling(epoch, y, data_train_mask, x, edge_index)
                loss += loss_l
            else:
                output = model(x, edge_index)
                loss += criterion(output[data_train_mask], y[data_train_mask], self.class_num_list)
        if not self.args.no_pseudo and epoch >= self.args.warmup:
            self.class_num_list_u = torch.tensor([(self.pred_label[self.pseudo_mask] == i).sum().item() for i in range(self.num_cls)])
            loss += criterion_u(output[self.pseudo_mask], self.pred_label[self.pseudo_mask], self.class_num_list_u) * self.args.lamda
        loss.backward()
        optimizer.step()

    def train(self):

        ## Fix seed ##
        seed_everything(self.seed)

        self.utilize_list = []  
        self.pseudo_acc = [] 
 

        if self.dataset == 'arxiv':
            self.data.y = self.data.y.reshape(1, -1)[0]

        if self.dataset in ['cs', 'physics', 'arxiv']:
            self.init_data_few()
        elif self.dataset == 'corafull':
            self.init_random()
        else:
            self.data_train_mask = self.data.train_mask.clone()
            self.data_val_mask = self.data.val_mask.clone()
            self.data_test_mask = self.data.test_mask.clone()

        if self.dataset == 'corafull':
            pass
        elif self.args.imb_ratio > 1:
            self.init_data_imb()
        else:
            self.init_data_few()

        self.model, self.optimizer, self.scheduler = self.init_model()

        self.model = self.model.to(self.device)
        self.criterion = self.criterion.to(self.device)

        best_val_acc_f1, test_bacc, test_acc, p, best_epoch = 0, 0, 0, 0, 0,
        for epoch in range(1, self.args.epochs+1):
            if not self.args.no_pseudo:
                self.get_pred_label()
            self.train_epoch(epoch)
            accs, baccs, f1s = self.test_epoch()
            print(
                    "Test Acc: {:.4f} | Test BAcc: {:.4f} | Test F1: {:.4f} | Best Acc: {:.4f} | Best Epoch: {}".format(
                         accs[2], baccs[2], f1s[2], test_acc, best_epoch
                    ))
            print("-" * 30)

            val_acc, val_bacc, val_f1 =accs[1], baccs[1], f1s[1]
            val_acc_f1 = (val_acc + val_f1) / 2.
            if val_acc_f1 > best_val_acc_f1:
                best_val_acc_f1 = val_acc_f1
                test_acc = accs[2]
                test_bacc = baccs[2]
                test_f1 = f1s[2]
                p = 0
                best_epoch = epoch
            else:
                p += 1
                if p == self.args.patience: break

        return best_val_acc_f1, test_acc, test_bacc, test_f1,