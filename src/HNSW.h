#ifndef HNSW_H
#define HNSW_H

#include <bits/stdc++.h>
#include <eigen3/Eigen/Dense>

namespace HNSW
{

struct   Node
{
    int index;
    int layer;
    std::map<int,std::vector<struct Node *>>Neighbours;
};

struct HNSW{
    int MaxLayer;
    int Mmax;
    Eigen::MatrixXf vectors;
    struct Node *Entry;
    std::vector<struct Node *> Nodes;
};
std::set<std::pair<float,struct Node *>> searchLayer(Eigen::VectorXf &q,HNSW *H,std::set<std::pair<float,struct Node *>> ep,int l,int k);
std::set<std::pair<float,struct Node *>> selectNeighbours(Eigen::VectorXf &q,std::set<std::pair<float,struct Node *>>&C,int K);
void insert(HNSW *H,Eigen::VectorXf &q,int maxCandidates,float normalisation);
std::set<std::pair<float,struct  Node *>> KNN(HNSW *H,Eigen::VectorXf &q,int K);
} 


#endif