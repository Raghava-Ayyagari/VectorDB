#ifndef HNSW_H
#define HNSW_H

#include <bits/stdc++.h>
#include <eigen3/Eigen/Dense>

namespace HNSW
{

#include <fstream>
#include <vector>
#include <map>
#include <string>
#include <eigen3/Eigen/Dense>

struct Node {
    int index;
    int layer;
    std::map<int, std::vector<struct Node *>> Neighbours;
};

struct HNSW {
    int MaxLayer;
    int Mmax;
    Eigen::MatrixXf vectors;
    struct Node *Entry = nullptr;
    std::vector<struct Node *> Nodes;

    void save(const std::string& filename) const {
        std::ofstream out(filename, std::ios::binary);
        if (!out) return;

        out.write(reinterpret_cast<const char*>(&MaxLayer), sizeof(MaxLayer));
        out.write(reinterpret_cast<const char*>(&Mmax), sizeof(Mmax));

        Eigen::Index rows = vectors.rows();
        Eigen::Index cols = vectors.cols();
        out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        if (rows * cols > 0) {
            out.write(reinterpret_cast<const char*>(vectors.data()), rows * cols * sizeof(float));
        }

        int entry_idx = (Entry != nullptr) ? Entry->index : -1;
        out.write(reinterpret_cast<const char*>(&entry_idx), sizeof(entry_idx));

        size_t num_nodes = Nodes.size();
        out.write(reinterpret_cast<const char*>(&num_nodes), sizeof(num_nodes));

        for (const Node* node : Nodes) {
            out.write(reinterpret_cast<const char*>(&node->index), sizeof(node->index));
            out.write(reinterpret_cast<const char*>(&node->layer), sizeof(node->layer));

            size_t map_size = node->Neighbours.size();
            out.write(reinterpret_cast<const char*>(&map_size), sizeof(map_size));

            for (const auto& [lyr, nbr_vec] : node->Neighbours) {
                out.write(reinterpret_cast<const char*>(&lyr), sizeof(lyr));

                size_t vec_size = nbr_vec.size();
                out.write(reinterpret_cast<const char*>(&vec_size), sizeof(vec_size));

                for (const Node* nbr : nbr_vec) {
                    int nbr_idx = (nbr != nullptr) ? nbr->index : -1;
                    out.write(reinterpret_cast<const char*>(&nbr_idx), sizeof(nbr_idx));
                }
            }
        }

        out.close();
    }

    void load(const std::string& filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) return;

        for (Node* node : Nodes) {
            delete node;
        }
        Nodes.clear();
        Entry = nullptr;

        in.read(reinterpret_cast<char*>(&MaxLayer), sizeof(MaxLayer));
        in.read(reinterpret_cast<char*>(&Mmax), sizeof(Mmax));

        Eigen::Index rows = 0;
        Eigen::Index cols = 0;
        in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        vectors.resize(rows, cols);
        if (rows * cols > 0) {
            in.read(reinterpret_cast<char*>(vectors.data()), rows * cols * sizeof(float));
        }

        int entry_idx = -1;
        in.read(reinterpret_cast<char*>(&entry_idx), sizeof(entry_idx));

        size_t num_nodes = 0;
        in.read(reinterpret_cast<char*>(&num_nodes), sizeof(num_nodes));

        Nodes.resize(num_nodes, nullptr);
        for (size_t i = 0; i < num_nodes; ++i) {
            Nodes[i] = new Node();
        }

        if (entry_idx >= 1 && entry_idx <= static_cast<int>(num_nodes)) {
            Entry = Nodes[entry_idx-1];
        }

        for (size_t i = 0; i < num_nodes; ++i) {
            Node* node = Nodes[i];
            in.read(reinterpret_cast<char*>(&node->index), sizeof(node->index));
            in.read(reinterpret_cast<char*>(&node->layer), sizeof(node->layer));

            size_t map_size = 0;
            in.read(reinterpret_cast<char*>(&map_size), sizeof(map_size));

            for (size_t m = 0; m < map_size; ++m) {
                int lyr = 0;
                in.read(reinterpret_cast<char*>(&lyr), sizeof(lyr));

                size_t vec_size = 0;
                in.read(reinterpret_cast<char*>(&vec_size), sizeof(vec_size));

                auto& nbr_vec = node->Neighbours[lyr];
                nbr_vec.resize(vec_size, nullptr);

                for (size_t v = 0; v < vec_size; ++v) {
                    int nbr_idx = -1;
                    in.read(reinterpret_cast<char*>(&nbr_idx), sizeof(nbr_idx));
                    if (nbr_idx >= 1 && nbr_idx <= static_cast<int>(num_nodes)) {
                        nbr_vec[v] = Nodes[nbr_idx-1];
                    }
                }
            }
        }

        in.close();
    }
};

std::set<std::pair<float,struct Node *>> searchLayer(Eigen::VectorXf &q,HNSW *H,std::set<std::pair<float,struct Node *>> ep,int l,int k);
std::set<std::pair<float,struct Node *>> selectNeighbours(Eigen::VectorXf &q,std::set<std::pair<float,struct Node *>>&C,int K);
void insert(HNSW *H,Eigen::VectorXf &q,int maxCandidates,float normalisation);
std::set<std::pair<float,struct  Node *>> KNN(HNSW *H,Eigen::VectorXf &q,int K,int searchK=50);
} 


#endif