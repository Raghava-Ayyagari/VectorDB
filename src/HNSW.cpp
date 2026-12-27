//defining the datastructre using oops

#include <bits/stdc++.h>
#include "HNSW.h"
#include <eigen3/Eigen/Dense>
#include <random>
#include <cmath>
namespace HNSW{

    std::set<std::pair<float,struct Node *>> searchLayer(Eigen::VectorXf &q,HNSW *H,std::set<std::pair<float,struct Node *>> ep,int l,int k){
        std::set<int> visited;
        for(auto it=ep.begin();it!=ep.end();it++){
            visited.insert((*it).second->index);
        }
        std::set<std::pair<float,struct Node *>>Candidates=ep;
        std::set<std::pair<float,struct Node *>>W=ep;
        while(!Candidates.empty()){
            std::pair<float,struct Node *>P=*Candidates.begin();
            float candidateClosest=P.first;
            struct Node *c=P.second;
            P=*W.rbegin();
            float elementFarthest=P.first;
            if(candidateClosest>elementFarthest){break;}
            Candidates.erase(std::prev(Candidates.end()));
            if(c->Neighbours.find(l)!=c->Neighbours.end()){
                for(struct Node * node:c->Neighbours[l]){
                    if(visited.find(node->index)==visited.end()){
                        visited.insert(node->index);
                        float distancefarthest=(*W.rbegin()).first;
                        float distance=((H->vectors.col(static_cast<Eigen::Index>(node->index)))-q).norm();
                        if(distancefarthest>distance||W.size()<k){
                            Candidates.insert({distance,node});
                            W.insert({distance,node});
                            if(W.size()>k){
                                W.erase(std::prev(W.end()));
                            }
                        }
                    }
                }
            }
        }
        return W;
    }

    std::set<std::pair<float,struct Node *>> selectNeighbours(Eigen::VectorXf &q,std::set<std::pair<float,struct Node *>>&C,int K){
        int i=0;
        std::set<std::pair<float,struct Node *>>W;
        for(auto it=C.begin();it!=C.end();it++){
            W.insert(*C.begin());
            i+=1;
            if(i==K){
                break;
            }
        }
        return W;
    }

    void insert(HNSW *H,Eigen::VectorXf &q,int maxCandidates,float normalisation){
        if(H->Entry==nullptr){
            std::random_device rd;
            std::mt19937 gen(rd());
            struct  Node * Q=new Node();
            Q->index=H->Nodes.size()+1;
            // Generates doubles in the range [0.0, 1.0)
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            int l=(int)((-1*normalisation)*((float)(std::log((double)dist(gen)))));
            Q->layer=l;
            H->vectors.conservativeResize(H->vectors.rows(),H->vectors.cols()+1);
            H->vectors.col(H->vectors.cols()-1)=q;
            H->Nodes.push_back(Q);
            H->Entry=Q;
            H->MaxLayer=l;
            //std::cout<<"inserted element index "<<H->Nodes.size()<<"\n";
            return;
        }
        std::set<std::pair<float,struct  Node *>>W;
        std::set<std::pair<float,struct  Node *>>ep={ { (H->vectors.col(static_cast<Eigen::Index>(H->Entry->index))-q).norm(),H->Entry  }  };
        std::random_device rd;
        std::mt19937 gen(rd());
        struct  Node * Q=new Node();
        Q->index=H->Nodes.size()+1;
        // Generates doubles in the range [0.0, 1.0)
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        int l=(int)((-1*normalisation)*((float)(std::log((double)dist(gen)))));
        Q->layer=l;
        for(int lc=H->MaxLayer;lc>l;lc-=1){
            ep=searchLayer(q,H,ep,lc,1);
            W=ep;
        }
        for(int lc=std::min(H->MaxLayer,l);lc>=0;lc-=1){
            W=searchLayer(q,H,ep,lc,maxCandidates);
            int M=(lc==0)?(2*H->Mmax):(H->Mmax);
            std::set<std::pair<float,struct  Node *>>Neigh=selectNeighbours(q,W,M);
            std::vector<struct Node *> Neighbours;
            Q->Neighbours.insert({lc,Neighbours});
            for(auto it=Neigh.begin();it!=Neigh.end();it++){
                std::pair<float,struct  Node *> Node=*it;
                Q->Neighbours[lc].push_back(Node.second);
                if(Node.second->Neighbours[lc].size()<M){
                    Node.second->Neighbours[lc].push_back(Q);
                }
                else{
                    float distance=(H->vectors.col(static_cast<Eigen::Index>(Node.second->index))-q).norm();
                    float maxdistance=0.0;
                    int index=0;
                    int maxindex=-1;
                    for(auto it:Node.second->Neighbours[lc]){
                        float curdis=(H->vectors.col(static_cast<Eigen::Index>(it->index))-q).norm();
                        if(curdis>maxdistance){
                            maxdistance=curdis;
                            maxindex=index;
                        }
                        index+=1;
                    }
                    if(maxdistance>distance&&maxindex>=0){
                        Node.second->Neighbours[lc].push_back(Q);
                        Node.second->Neighbours[lc].erase( Node.second->Neighbours[lc].begin()+maxindex);
                    }
                }
            }
            ep=W;
        }
        H->vectors.conservativeResize(H->vectors.rows(),H->vectors.cols()+1);
        H->vectors.col(H->vectors.cols()-1)=q;
        H->Nodes.push_back(Q);
        if(H->MaxLayer<l){
            H->Entry=Q;
            H->MaxLayer=l;
        }
        //std::cout<<"inserted element index "<<H->Nodes.size()<<"\n";
    }


    std::set<std::pair<float,struct  Node *>> KNN(HNSW *H,Eigen::VectorXf &q,int K){
        std::set<std::pair<float,struct  Node *>>ep={ { (H->vectors.col(static_cast<Eigen::Index>(H->Entry->index))-q).norm(),H->Entry  }  };
        for(int lc=H->MaxLayer;lc>0;lc-=1){
            ep=searchLayer(q,H,ep,lc,1);
        }
        return searchLayer(q,H,ep,0,K);
    }
};