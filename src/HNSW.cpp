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
            Candidates.erase(Candidates.begin());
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
            W.insert(*(it));
            i+=1;
            if(i==K){
                break;
            }
        }
        return W;
    }

    void insert(HNSW *H,Eigen::VectorXf &q,int maxCandidates,float normalisation){
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dist(0.0, 1.0);

        struct Node * Q=new Node();
        Q->index=H->Nodes.size()+1;
        int l=(int)((-1*normalisation)*((float)(std::log((double)dist(gen)))));
        Q->layer=l;

        if(H->Entry==nullptr){
            H->vectors.conservativeResize(H->vectors.rows(),H->vectors.cols()+1);
            H->vectors.col(H->vectors.cols()-1)=q;
            H->Nodes.push_back(Q);
            H->Entry=Q;
            H->MaxLayer=l;
            return;
        }

        std::set<std::pair<float,struct Node *>> W;
        std::set<std::pair<float,struct Node *>> ep={ { (H->vectors.col(H->Entry->index)-q).norm(),H->Entry } };

        for(int lc=H->MaxLayer;lc>l;lc-=1){
            ep=searchLayer(q,H,ep,lc,1);
        }

        for(int lc=std::min(H->MaxLayer,l);lc>=0;lc-=1){
            W=searchLayer(q,H,ep,lc,maxCandidates);
            int M=(lc==0)?(2*H->Mmax):(H->Mmax);
            std::set<std::pair<float,struct Node *>> Neigh=selectNeighbours(q,W,M);

            for(auto &p:Neigh){
                struct Node *n=p.second;
                Q->Neighbours[lc].push_back(n);
                std::vector<struct Node *> &nbrs=n->Neighbours[lc];

                if((int)nbrs.size()<M){
                    nbrs.push_back(Q);
                }
                else{
                    // CHANGED: distances are measured from n, not from q
                    Eigen::VectorXf base=H->vectors.col(n->index);
                    float distance=(q-base).norm();
                    float maxdistance=0.0f;
                    int maxindex=-1;
                    for(int j=0;j<(int)nbrs.size();j++){
                        float curdis=(H->vectors.col(nbrs[j]->index)-base).norm();
                        if(curdis>maxdistance){
                            maxdistance=curdis;
                            maxindex=j;
                        }
                    }
                    if(maxindex>=0 && distance<maxdistance){
                        nbrs[maxindex]=Q;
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
    }


    std::set<std::pair<float,struct  Node *>> KNN(HNSW *H,Eigen::VectorXf &q,int K,int searchK){
        std::set<std::pair<float,struct  Node *>>ep={ { (H->vectors.col(static_cast<Eigen::Index>(H->Entry->index))-q).norm(),H->Entry  }  };
        for(int lc=H->MaxLayer;lc>0;lc-=1){
            ep=searchLayer(q,H,ep,lc,1);
        }
        std::set<std::pair<float,struct Node *>> Nbrs= searchLayer(q,H,ep,0,std::max(searchK,K));
        while((int)Nbrs.size()>K){
            Nbrs.erase(std::prev(Nbrs.end()));
        }
        return Nbrs;
    }
};