import math

import numpy as np
import matplotlib.pyplot as plt


### Chi square table values ###
# The first key is the degree of freedom 
# The second key is the p-value cut-off
# The values are the chi-statistic that you need to use in the pruning

chi_table = {1: {0.5 : 0.45,
             0.25 : 1.32,
             0.1 : 2.71,
             0.05 : 3.84,
             0.0001 : 100000},
         2: {0.5 : 1.39,
             0.25 : 2.77,
             0.1 : 4.60,
             0.05 : 5.99,
             0.0001 : 100000},
         3: {0.5 : 2.37,
             0.25 : 4.11,
             0.1 : 6.25,
             0.05 : 7.82,
             0.0001 : 100000},
         4: {0.5 : 3.36,
             0.25 : 5.38,
             0.1 : 7.78,
             0.05 : 9.49,
             0.0001 : 100000},
         5: {0.5 : 4.35,
             0.25 : 6.63,
             0.1 : 9.24,
             0.05 : 11.07,
             0.0001 : 100000},
         6: {0.5 : 5.35,
             0.25 : 7.84,
             0.1 : 10.64,
             0.05 : 12.59,
             0.0001 : 100000},
         7: {0.5 : 6.35,
             0.25 : 9.04,
             0.1 : 12.01,
             0.05 : 14.07,
             0.0001 : 100000},
         8: {0.5 : 7.34,
             0.25 : 10.22,
             0.1 : 13.36,
             0.05 : 15.51,
             0.0001 : 100000},
         9: {0.5 : 8.34,
             0.25 : 11.39,
             0.1 : 14.68,
             0.05 : 16.92,
             0.0001 : 100000},
         10: {0.5 : 9.34,
              0.25 : 12.55,
              0.1 : 15.99,
              0.05 : 18.31,
              0.0001 : 100000},
         11: {0.5 : 10.34,
              0.25 : 13.7,
              0.1 : 17.27,
              0.05 : 19.68,
              0.0001 : 100000}}

def calc_gini(data):
    """
    Calculate gini impurity measure of a dataset.
 
    Input:
    - data: any dataset where the last column holds the labels.
 
    Returns:
    - gini: The gini impurity value.
    """
    # Get the last column (class labels)
    labels = data[:, -1]
    # Get unique labels and their counts
    _, counts = np.unique(labels, return_counts=True)
    # Calculate proportions
    proportions = counts / len(labels)
    # Calculate gini impurity
    gini = 1 - np.sum(proportions ** 2)
    return gini

def calc_entropy(data):
    """
    Calculate the entropy of a dataset.

    Input:
    - data: any dataset where the last column holds the labels.

    Returns:
    - entropy: The entropy value.
    """
    # Get the last column (class labels)
    labels = data[:, -1]
    # Get unique labels and their counts
    _, counts = np.unique(labels, return_counts=True)
    # Calculate proportions
    proportions = counts / len(labels)
    # Calculate entropy
    entropy = -np.sum(proportions * np.log2(proportions))
    return entropy

class DecisionNode:

    
    def __init__(self, data, impurity_func, feature=-1,depth=0, chi=1, max_depth=1000, gain_ratio=False):
        
        self.data = data # the data instances associated with the node
        self.terminal = False # True iff node is a leaf
        self.feature = feature # column index of feature/attribute used for splitting the node
        self.pred = self.calc_node_pred() # the class prediction associated with the node
        self.depth = depth # the depth of the node
        self.children = [] # the children of the node (array of DecisionNode objects)
        self.children_values = [] # the value associated with each child for the feature used for splitting the node
        self.max_depth = max_depth # the maximum allowed depth of the tree
        self.chi = chi # the P-value cutoff used for chi square pruning
        self.impurity_func = impurity_func # the impurity function to use for measuring goodness of a split
        self.gain_ratio = gain_ratio # True iff GainRatio is used to score features
        self.feature_importance = 0
    
    def calc_node_pred(self):
        """
        Calculate the node's prediction.

        Returns:
        - pred: the prediction of the node
        """
        # Get the last column (class labels)
        labels = self.data[:, -1]
        # Get unique labels and their counts
        unique_labels, counts = np.unique(labels, return_counts=True)
        # Return the label with highest count
        return unique_labels[np.argmax(counts)]
        
    def add_child(self, node, val):
        """
        Adds a child node to self.children and updates self.children_values

        This function has no return value
        """
        self.children.append(node)
        self.children_values.append(val)
    
    def goodness_of_split(self, feature):
            """
            Calculate the goodness of split of a dataset given a feature and impurity function.

            Input:
            - feature: the feature index the split is being evaluated according to.

            Returns:
            - goodness: the goodness of split
            - groups: a dictionary holding the data after splitting
                      according to the feature values.
            """
            goodness = 0
            groups = {} # groups[feature_value] = data_subset
            
            # Set the impurity function based on gain_ratio flag
            impurity_func = calc_entropy if self.gain_ratio else self.impurity_func

            impurity_before = impurity_func(self.data)

            values = np.unique(self.data[:, feature])
            total_size = len((self.data))
            split_info = 0
            sigma = 0
            for val in values:
                subset = self.data[self.data[:, feature] == val]
                groups[val] = subset
                proportion = len(subset) / total_size
                sigma += proportion * impurity_func(subset)
                if proportion > 0:
                    split_info += proportion * np.log2(proportion)

            info_gain = impurity_before - sigma

            if not self.gain_ratio:
                return info_gain,groups
            if split_info == 0:
                return 0, groups

            split_info = -split_info
            goodness = info_gain / split_info
            return goodness, groups
        
    def calc_feature_importance(self, n_total_sample):
        """
        Calculate the selected feature importance.
        
        Input:
        - n_total_sample: the number of samples in the dataset.

        This function has no return value - it stores the feature importance in 
        self.feature_importance
        """
        size = len(self.data)
        size_train = n_total_sample
        proportion = size / size_train
        goodness,_ = self.goodness_of_split(self.feature)
        self.feature_importance = goodness * proportion
    
    def split(self):
        """
        Splits the current node according to the self.impurity_func. This function finds
        the best feature to split according to and create the corresponding children.
        This function should support pruning according to self.chi and self.max_depth.

        This function has no return value
        """
        if self.depth == self.max_depth:
            self.terminal = True
            return
            
        # Find best feature to split on
        best_feature = -1
        best_feature_goodness = -1
        best_children = None
        
        for feature in range(self.data.shape[1] - 1):  # -1 to exclude the label column
            goodness, children = self.goodness_of_split(feature)
            if goodness > best_feature_goodness:
                best_feature_goodness = goodness
                best_feature = feature
                best_children = children
                
        # If no good split found, make this a terminal node
        if best_feature == -1:
            self.terminal = True
            return
            
        # Perform chi-square test if chi pruning is enabled
        if self.chi < 1:  # chi=1 means no pruning
            # Calculate chi-square statistic
            chi_square = 0
            total_samples = len(self.data)
            parent_labels, parent_counts = np.unique(self.data[:, -1], return_counts=True)
            parent_class_counts = dict(zip(parent_labels, parent_counts))
            
            for val, child_data in best_children.items():
                child_labels, child_counts = np.unique(child_data[:, -1], return_counts=True)
                child_class_counts = dict(zip(child_labels, child_counts))
                child_size = len(child_data)
                
                # Calculate expected counts for each class
                for class_val in parent_class_counts:
                    expected = (parent_class_counts[class_val] / total_samples) * child_size
                    observed = child_class_counts.get(class_val, 0)
                    if expected > 0:  # Avoid division by zero
                        chi_square += ((observed - expected) ** 2) / expected
            
            # Get degrees of freedom: (num_classes - 1) * (num_splits - 1)
            num_classes = len(parent_class_counts)
            num_splits = len(best_children)
            df = (num_classes - 1) * (num_splits - 1)
            
            if df > 0:
                # Get critical value from chi-square table
                critical_value = chi_table[df][self.chi]
                # If chi-square statistic is less than critical value, don't split
                if chi_square < critical_value:
                    self.terminal = True
                    return
            # else: if df == 0, allow the split (do nothing)
        
        # Set the feature and create child nodes
        self.feature = best_feature
        for val, child_data in best_children.items():
            child = DecisionNode(
                data=child_data,
                impurity_func=self.impurity_func,
                depth=self.depth + 1,
                chi=self.chi,
                max_depth=self.max_depth,
                gain_ratio=self.gain_ratio
            )
            self.add_child(child, val)
                
    def depth_of_node(self):
        if self.terminal:
            return self.depth
        else:
            return max(child.depth_of_node() for child in self.children)
        

class DecisionTree:
    def __init__(self, data, impurity_func, feature=-1, chi=1, max_depth=1000, gain_ratio=False):
        self.data = data # the training data used to construct the tree
        self.root = None # the root node of the tree
        self.max_depth = max_depth # the maximum allowed depth of the tree
        self.chi = chi # the P-value cutoff used for chi square pruning
        self.impurity_func = impurity_func # the impurity function to be used in the tree
        self.gain_ratio = gain_ratio #
        
        
    def build_tree(self):
        """
        Build a tree using the given impurity measure and training dataset. 
        You are required to fully grow the tree until all leaves are pure 
        or the goodness of split is 0.

        This function has no return value
        """
        self.root = DecisionNode(
            data=self.data,
            impurity_func=self.impurity_func,
            depth=0,
            chi=self.chi,
            max_depth=self.max_depth,
            gain_ratio=self.gain_ratio
        )
        n_total_sample = len(self.data)
        self._build_tree_recursive(self.root, n_total_sample)

    def _build_tree_recursive(self, node, n_total_sample):
        # Compute feature importance for this node
        node.calc_feature_importance(n_total_sample)
        # If node is terminal, stop
        if node.terminal:
            return
        # If node is pure, stop
        if len(np.unique(node.data[:, -1])) == 1:
            node.terminal = True
            return
        # Try to split the node
        node.split()
        # Recurse for each child
        for child in node.children:
            self._build_tree_recursive(child, n_total_sample)

    def predict(self, instance):
        """
        Predict a given instance
     
        Input:
        - instance: an row vector from the dataset. Note that the last element 
                    of this vector is the label of the instance.
     
        Output: the prediction of the instance.
        """
        # Start at the root node
        current_node = self.root
        
        # Traverse the tree until we reach a leaf node
        while not current_node.terminal:
            # Get the feature value for this node's split
            feature_value = instance[current_node.feature]
            
            # Find the child node corresponding to this feature value
            found_child = False
            for i, child_value in enumerate(current_node.children_values):
                if child_value == feature_value:
                    current_node = current_node.children[i]
                    found_child = True
                    break
            
            # If no matching child found, return current node's prediction
            if not found_child:
                break
        
        # Return the prediction of the leaf node we reached
        return current_node.pred

    def calc_accuracy(self, dataset):
        """
        Predict a given dataset 
     
        Input:
        - dataset: the dataset on which the accuracy is evaluated
     
        Output: the accuracy of the decision tree on the given dataset (%).
        """
        accuracy = 0
        for instance in dataset:
            if self.predict(instance) == instance[-1]:
                accuracy += 1
        accuracy /= len(dataset)
        return accuracy
        

def depth_pruning(X_train, X_validation):
    """
    Calculate the training and validation accuracies for different depths
    using the best impurity function and the gain_ratio flag you got
    previously. 

    Input:
    - X_train: the training data where the last column holds the labels
    - X_validation: the validation data where the last column holds the labels
 
    Output: the training and validation accuracies per max depth
    """
    training = []
    validation  = []
    root = None
    for max_depth in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        tree = DecisionTree(X_train,max_depth=max_depth,impurity_func=calc_entropy,gain_ratio=True)
        tree.build_tree()
        training_acc = tree.calc_accuracy(X_train)
        validation_acc = tree.calc_accuracy(X_validation)
        training.append(training_acc)
        validation.append(validation_acc)
    return training, validation


def chi_pruning(X_train, X_validation):
    """
    Calculate the training and validation accuracies for different chi values
    using the best impurity function and the gain_ratio flag you got
    previously. 

    Input:
    - X_train: the training data where the last column holds the labels
    - X_validation: the validation data where the last column holds the labels
 
    Output:
    - chi_training_acc: the training accuracy per chi value
    - chi_validation_acc: the validation accuracy per chi value
    - depth: the tree depth for each chi value
    """
    chi_training_acc = []
    chi_validation_acc = []
    depth = []
    
    # Chi values to test
    chi_values = [1, 0.5, 0.25, 0.1, 0.05, 0.0001]
    
    for chi in chi_values:
        # Create and build tree with current chi value
        tree = DecisionTree(X_train, impurity_func=calc_entropy, chi=chi, gain_ratio=True)
        tree.build_tree()
        
        # Calculate accuracies
        training_acc = tree.calc_accuracy(X_train)
        validation_acc = tree.calc_accuracy(X_validation)
        
        # Get tree depth
        tree_depth = tree.root.depth_of_node()
        
        # Store results
        chi_training_acc.append(training_acc)
        chi_validation_acc.append(validation_acc)
        depth.append(tree_depth)
    
    return chi_training_acc, chi_validation_acc, depth


def count_nodes(node):
    """
    Count the number of node in a given tree
 
    Input:
    - node: a node in the decision tree.
 
    Output: the number of node in the tree.
    """
    n_nodes = 0
    if node is not None:
        n_nodes += 1 + sum(count_nodes(child) for child in node.children)
    return n_nodes






